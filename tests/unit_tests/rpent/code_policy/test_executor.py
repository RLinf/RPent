# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Security, resource-limit, cancellation, and ergonomics tests for ``executor``."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from rpent.code_policy.executor import MAX_INT_BITS, MAX_OUTPUT_BYTES
from rpent.code_policy.runtime import (
    CLOSE_WAIT_TIMEOUT_S,
    CancelReason,
    CellCallLimitError,
    CellCancelHandle,
    CellOutcome,
    CellRunner,
)


def _exec(tmp_path: Path, code: str, *, timeout_s: float = 5.0):
    runner = CellRunner(
        tools=["ping", "3d-dock__read"],
        dispatch=lambda name, args: {"tool": name, "args": args},
        workspace=tmp_path,
    )
    return runner.execute(code, timeout_s=timeout_s)


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os",
        "import sys",
        "from math import *",
        "from math import factorial",
        "import math; math.factorial(5)",
        "import math; math.comb(5, 2)",
        "import math; math.lcm(4, 6)",
        "getattr(robo, '_tools', None)",
        "getattr(robo, '_secret', 'fallback')",
        "(1).__class__",
        "''.__class__.__mro__",
        "getattr(1, '__class__')",
        "class Foo:\n    pass\n",
        "with open('x') as f:\n    pass\n",
        "try:\n    1 / 0\nexcept:\n    pass\n",
        "try:\n    1 / 0\nexcept BaseException:\n    pass\n",
        "try:\n    1 / 0\nfinally:\n    print('hi')\n",
        "x = 1\ndef f():\n    global x\n    x = 2\n",
        "def f():\n    yield 1\n",
        "async def f():\n    pass\n",
        "def f():\n    pass\nf.x = 1\n",
        "del robo.ping",
        "__rpent_step__()",
        "f'{1:{10}}'",
        "f'{1:>100}'",
        "'{}'.format(1)",
        "isinstance(1, ValueError)",
        "print(1, file=1)",
        "d = {'a': 1}\nd2 = {**d}\n",
        "a = [1, 2]\na[0:1] = [3, 4]\n",
        "s = {1, 2}\n",
        "x = 1 << 2\n",
        f"x = {1 << (MAX_INT_BITS + 1)}",
        "(" * 70 + "1" + ")" * 70,
    ],
)
def test_executor_blocks_disallowed_syntax_and_escapes(
    tmp_path: Path, bad_code: str
) -> None:
    res = _exec(tmp_path, bad_code)
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "CellPolicyError"


@pytest.mark.parametrize(
    "bomb_code",
    [
        "for _ in range(1000):\n    for _ in range(1000):\n        pass\n",
        "x = 0\nwhile True:\n    x += 1\n",
        "def rec(n):\n    return rec(n + 1)\nrec(0)\n",
        "f = lambda n: f(n + 1)\nf(0)\n",
        "9 ** 9 ** 9",
        "x = 2 ** 4000\nfor _ in range(100):\n    x = x + x\n",
        "x = 2 ** 4000\nfor _ in range(100):\n    x = x - (-x)\n",
        "'a' * 100000",
        "a = [1] * 40000\nb = a + a\n",
        "a = [1] * 40000\na += a\n",
        "a = [1] * 40000\na *= 2\n",
        "a = [1] * 40000\na.extend(a)\n",
        "range(10**9)",
        "s = 'a' * 1000\n','.join([s] * 100)\n",
        "s = 'a' * 1000\ns.replace('a', 'b' * 100)\n",
        "int('9' * 4000)",
        "sleep(10)",
    ],
)
def test_executor_enforces_resource_bounds(tmp_path: Path, bomb_code: str) -> None:
    res = _exec(tmp_path, bomb_code)
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "CellResourceError"


def test_policy_and_resource_errors_cannot_be_swallowed_by_except_exception(
    tmp_path: Path,
) -> None:
    res = _exec(
        tmp_path,
        "try:\n"
        "    while True:\n"
        "        pass\n"
        "except Exception:\n"
        "    memo['escaped'] = True\n",
    )
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "CellResourceError"
    assert res.memo is None

    policy_res = _exec(
        tmp_path,
        "try:\n"
        "    getattr(1, '__class__')\n"
        "except Exception:\n"
        "    memo['escaped'] = True\n",
    )
    assert policy_res.outcome is CellOutcome.EXCEPTION
    assert policy_res.exception is not None
    assert policy_res.exception.type == "CellPolicyError"
    assert policy_res.memo is None


def test_in_place_augassign_preserves_aliasing_and_iterable_iadd(
    tmp_path: Path,
) -> None:
    runner = CellRunner(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    res = runner.execute(
        "items = memo.setdefault('items', [])\n"
        "items += (1, 2)\n"
        "items *= 2\n"
        "d = {'a': [1]}\n"
        "d['a'] += (3,)\n"
        "memo['d'] = d\n",
        memo={},
        timeout_s=5.0,
    )
    assert res.outcome is CellOutcome.COMPLETED
    assert res.memo == {"items": [1, 2, 1, 2], "d": {"a": [1, 3]}}


def test_cyclic_memo_raises_value_error_without_hanging(tmp_path: Path) -> None:
    res = _exec(
        tmp_path,
        "x = []\nx.append(x)\nmemo['x'] = x\n",
        timeout_s=5.0,
    )
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "ValueError"
    assert res.elapsed_s < 2.0


def test_call_limit_rolls_back_memo_and_sets_outcome(tmp_path: Path) -> None:
    calls = 0

    def _limited(name: str, args: dict) -> dict:
        nonlocal calls
        del name, args
        calls += 1
        if calls > 1:
            raise CellCallLimitError("limit reached")
        return {"ok": True}

    runner = CellRunner(tools=["ping"], dispatch=_limited, workspace=tmp_path)
    res = runner.execute(
        "memo['before'] = 1\n"
        "robo.ping()\n"
        "try:\n"
        "    robo.ping()\n"
        "except Exception:\n"
        "    memo['swallowed'] = True\n",
        memo={"kept": 42},
        timeout_s=5.0,
    )
    assert res.outcome is CellOutcome.CALL_LIMIT
    assert res.memo is None


def test_hanging_dispatch_is_orphaned_on_timeout_and_cannot_redispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rpent.code_policy.runtime as runtime_mod

    monkeypatch.setattr(runtime_mod, "CLOSE_WAIT_TIMEOUT_S", 0.05)
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def _dispatch(name: str, args: dict) -> dict:
        calls.append(name)
        if name == "hang":
            entered.set()
            release.wait(timeout=5.0)
        return {"ok": True, "args": args}

    runner = CellRunner(tools=["hang", "ping"], dispatch=_dispatch, workspace=tmp_path)
    try:
        res = runner.execute("robo.hang()\nrobo.ping()\n", timeout_s=0.1)
        assert entered.is_set()
        assert res.outcome is CellOutcome.TIMED_OUT
        assert res.timed_out is True
        assert res.interrupted is True
    finally:
        release.set()

    # Give the orphaned thread a brief moment to wake; it must NOT dispatch robo.ping.
    threading.Event().wait(0.05)
    assert calls == ["hang"]


def test_external_cancel_wakes_without_waiting_full_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rpent.code_policy.runtime as runtime_mod

    monkeypatch.setattr(runtime_mod, "CLOSE_WAIT_TIMEOUT_S", 0.05)
    entered = threading.Event()
    release = threading.Event()

    def _dispatch(name: str, args: dict) -> dict:
        del name, args
        entered.set()
        release.wait(timeout=5.0)
        return {"ok": True}

    runner = CellRunner(tools=["hang"], dispatch=_dispatch, workspace=tmp_path)
    handle = CellCancelHandle()

    def _canceller() -> None:
        assert entered.wait(timeout=2.0)
        handle.cancel("stop now", reason=CancelReason.EXTERNAL)

    t = threading.Thread(target=_canceller, daemon=True)
    t.start()
    try:
        res = runner.execute("robo.hang()", timeout_s=30.0, cancel_handle=handle)
        assert res.outcome is CellOutcome.CANCELLED
        assert res.elapsed_s < CLOSE_WAIT_TIMEOUT_S
    finally:
        release.set()
        t.join(timeout=1.0)


def test_executor_ergonomics_and_cancel_handle_sleep(tmp_path: Path) -> None:
    res = _exec(
        tmp_path,
        "import math\n"
        "from math import atan2, pi as PI\n"
        "def norm(x, y):\n"
        "    return math.hypot(x, y)\n"
        "vals = [norm(3, 4), round(atan2(1, 1) / PI, 2)]\n"
        "try:\n"
        "    int('bad')\n"
        "except ValueError:\n"
        "    vals.append(99)\n"
        "r = getattr(robo, '3d-dock__read')(idx=1)\n"
        "assert getattr(robo, 'missing_tool', 'ok') == 'ok'\n"
        "assert isinstance(vals, list)\n"
        "assert all(v > 0 for v in vals)\n"
        "sleep(0.01)\n"
        "memo['vals'] = vals\n"
        "print(f'vals={vals} tool={r[\"tool\"]}')\n",
    )
    assert res.outcome is CellOutcome.COMPLETED
    assert res.exception is None
    assert res.memo == {"vals": [5.0, 0.25, 99]}
    assert "vals=[5.0, 0.25, 99] tool=3d-dock__read" in res.stdout


def test_dispatch_exception_truncates_host_traceback_and_caps_output(
    tmp_path: Path,
) -> None:
    def _boom(name: str, args: dict) -> dict:
        del name, args
        raise ValueError("secret host failure")

    runner = CellRunner(tools=["boom"], dispatch=_boom, workspace=tmp_path)
    res = runner.execute("robo.boom()", timeout_s=5.0)
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert "secret host failure" in res.exception.message
    assert "_boom" not in res.exception.traceback

    # Truncated print output preserves [output truncated] marker.
    out_res = _exec(
        tmp_path,
        "for _ in range(2000):\n    print('abcdefghij' * 2)\n",
    )
    assert out_res.outcome is CellOutcome.COMPLETED
    assert "[output truncated]" in out_res.stdout
    assert len(out_res.stdout.encode("utf-8")) <= MAX_OUTPUT_BYTES + len(
        "\n[output truncated]"
    )
