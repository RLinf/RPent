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
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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
    assert res.memo is None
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
    assert res.memo is None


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


@pytest.mark.parametrize(
    "expr",
    [
        "__rpent_call()",
        "__rpent_call('move')",
        "__rpent_call('move', 'not-a-dict')",
        "__rpent_call(123, {})",
        "__rpent_call('move', {}, None)",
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


def test_monty_rpent_call_resumes_wire_serialization_recursion_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import runtime as runtime_mod

    called: list[str] = []
    orig_dumps = runtime_mod.json.dumps

    def _boom(obj: Any, *args: Any, **kwargs: Any) -> str:
        if isinstance(obj, dict) and "x" in obj:
            raise RecursionError("nested")
        return orig_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(runtime_mod.json, "dumps", _boom)
    runner = _make_runner(tmp_path, tools=["move"])
    res = runner.execute(
        "try:\n    robo.move(x=1)\nexcept RecursionError as exc:\n    print(str(exc))",
        dispatch=lambda name, args: called.append(name) or {"ok": True},
        timeout_s=5.0,
        max_calls=5,
    )
    assert res.outcome is CellOutcome.COMPLETED
    assert res.stdout == "nested\n"
    assert called == []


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


def test_monty_wall_clock_deadline_stops_pure_python_after_slow_robo_call(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def slow_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(name)
        time.sleep(0.8)
        return {"ok": True}

    runner = _make_runner(tmp_path)
    started = time.monotonic()
    res = runner.execute(
        "memo['a'] = 1\nrobo.move(step=1)\nwhile True:\n    pass",
        dispatch=slow_dispatch,
        timeout_s=1.2,
        max_calls=5,
    )
    elapsed = time.monotonic() - started
    assert res.outcome is CellOutcome.TIMED_OUT
    assert res.timed_out is True
    assert res.memo is None
    assert calls == ["move"]
    assert elapsed < 1.8


def test_monty_extract_memo_propagates_timeout_cancel_and_crash() -> None:
    import pydantic_monty as pm

    from rpent.code_policy import runtime as runtime_mod

    with pm.Monty(min_processes=1, max_processes=1) as pool:
        with pool.checkout(
            script_name="cap_timeout.py",
            limits=pm.ResourceLimits(max_feed_duration_secs=0.05),
            type_check=False,
        ) as s:
            with pytest.raises(pm.MontyRuntimeError) as timeout_info:
                s.feed_run("while True:\n    pass")
        with pool.checkout(
            script_name="cap_boom.py",
            limits=pm.ResourceLimits(max_feed_duration_secs=5.0),
            type_check=False,
        ) as s:
            with pytest.raises(pm.MontyRuntimeError) as runtime_info:
                s.feed_run("raise RuntimeError('boom')")
        with pool.checkout(
            script_name="cap_crash.py",
            limits=pm.ResourceLimits(max_feed_duration_secs=5.0),
            type_check=False,
        ) as s:
            os.kill(s.worker_pid, signal.SIGKILL)
            with pytest.raises(pm.MontyCrashedError) as crash_info:
                s.feed_run("1")

    def _raising(exc: Exception) -> Any:
        def _feed_run(_code: str) -> Any:
            raise exc

        return SimpleNamespace(feed_run=_feed_run)

    memo, cell_exc = runtime_mod._extract_memo(
        _raising(runtime_info.value),
        cancelled=lambda: False,
        deadline_exceeded=lambda: False,
    )
    assert memo is None and cell_exc is not None and cell_exc.type == "RuntimeError"

    for exc, cancelled, deadline in (
        (timeout_info.value, False, False),
        (runtime_info.value, True, False),
        (runtime_info.value, False, True),
        (crash_info.value, False, False),
    ):
        with pytest.raises(type(exc)):
            runtime_mod._extract_memo(
                _raising(exc),
                cancelled=lambda _c=cancelled: _c,
                deadline_exceeded=lambda _d=deadline: _d,
            )


def _track_sleep_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, list[tuple[float, float]]]:
    from rpent.code_policy import runtime as runtime_mod

    orig_sleep = runtime_mod._sleep_interruptible
    entered = threading.Event()
    calls: list[tuple[float, float]] = []

    def _wrapped(seconds: float, **kwargs: Any) -> Any:
        t0 = time.monotonic()
        entered.set()
        out = orig_sleep(seconds, **kwargs)
        calls.append((seconds, time.monotonic() - t0))
        return out

    monkeypatch.setattr(runtime_mod, "_sleep_interruptible", _wrapped)
    return entered, calls


def test_monty_supports_time_sleep_within_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, calls = _track_sleep_calls(monkeypatch)
    res = _make_runner(tmp_path).execute(
        "import time\n"
        "from time import sleep\n"
        "time.sleep(0)\n"
        "time.sleep(0.04)\n"
        "sleep(0.04)\n"
        "memo['slept'] = True",
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=5,
    )
    assert res.outcome is CellOutcome.COMPLETED
    assert res.memo == {"slept": True}
    assert [secs for secs, _ in calls] == [0.0, 0.04, 0.04]
    assert sum(dt for _, dt in calls) >= 0.06


@pytest.mark.parametrize("mode", ["hook_only", "polling_only"])
def test_monty_sleep_cancelled_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    entered, _ = _track_sleep_calls(monkeypatch)
    cancel_flag = threading.Event()
    hook_cbs: list[Callable[[], None]] = []
    kwargs: dict[str, Any] = (
        {"register_cancel": lambda cb: (hook_cbs.append(cb), lambda: None)[1]}
        if mode == "hook_only"
        else {"is_cancelled": cancel_flag.is_set}
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(
            _make_runner(tmp_path).execute,
            "import time\nmemo['x'] = 1\ntime.sleep(5.0)",
            dispatch=_default_dispatch,
            timeout_s=10.0,
            max_calls=5,
            **kwargs,
        )
        assert entered.wait(timeout=5.0)
        time.sleep(0.02)
        cancel_at = time.monotonic()
        if mode == "hook_only":
            for cb in list(hook_cbs):
                cb()
        else:
            cancel_flag.set()
        res = fut.result(timeout=5.0)
        wake_elapsed = time.monotonic() - cancel_at

    assert res.outcome is CellOutcome.CANCELLED
    assert res.memo is None
    assert wake_elapsed < 1.5


def test_monty_sleep_respects_cell_wall_clock_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, calls = _track_sleep_calls(monkeypatch)
    started = time.monotonic()

    def slow_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        remaining = (started + 1.45) - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        return {"ok": True}

    res = _make_runner(tmp_path).execute(
        "import time\nmemo['a'] = 1\nrobo.move(step=1)\ntime.sleep(1.75)",
        dispatch=slow_dispatch,
        timeout_s=2.4,
        max_calls=5,
    )
    assert entered.is_set()
    assert len(calls) == 1
    assert res.outcome is CellOutcome.TIMED_OUT
    assert res.timed_out is True
    assert res.memo is None
    assert calls[0][1] < 1.4
