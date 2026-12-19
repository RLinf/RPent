# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for transactional cross-cell ``memo`` persistence in code policy."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from rpent.code_policy.runtime import MAX_MEMO_BYTES, CellOutcome, CellRunner
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)

_SHADOW_BUILTINS = (
    'str = "mug"\ndict = {}\ntype = 1\nisinstance = None\njson = 123\nTypeError = 999\n'
)


@contextmanager
def _provider_ctx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    timeout_s: float = 5.0,
    extra_tools: tuple = (),
) -> Iterator[tuple[CodePolicyTools, Toolkit]]:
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
    try:
        yield provider, robot
    finally:
        provider.close()
        robot.close()


def _cell_json(root: Path, cell_id: int) -> dict:
    return json.loads(
        (root / "code_policy" / f"cell_{cell_id:06d}.json").read_text(encoding="utf-8")
    )


def test_memo_persists_across_cells_with_mutation_reassignment_and_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _provider_ctx(tmp_path, monkeypatch) as (provider, _):
        assert provider.memo == {}
        assert provider.execute_tool("python", {"code": "memo['a'] = 1"}).data[
            "memo"
        ] == {"a": 1}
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
        expected = {"a": 2, "root": 7, "arr": [1, 2]}
        assert second.data["exception"] is None
        assert second.data["memo"] == expected
        assert provider.memo == expected

        third = provider.execute_tool(
            "python", {"code": "print(memo['a'], memo['root'], memo['arr'])"}
        )
        assert third.data["stdout"] == "2 7 [1, 2]\n"
        assert third.data["memo"] == expected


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
    baseline = {"a": 1, "nested": {"k": 2}}
    with _provider_ctx(tmp_path, monkeypatch) as (provider, _):
        provider.execute_tool(
            "python", {"code": "memo['a'] = 1\nmemo['nested'] = {'k': 2}"}
        )
        failed = provider.execute_tool("python", {"code": bad_code})
        assert failed.data["exception"]["type"] == expected_exception
        assert failed.data["memo"] == baseline
        assert provider.memo == baseline
        assert _cell_json(tmp_path, 2)["memo"] == baseline
        assert (
            provider.execute_tool("python", {"code": "print(memo)"}).data["stdout"]
            == f"{baseline!r}\n"
        )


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

    with _provider_ctx(tmp_path, monkeypatch, timeout_s=0.15, extra_tools=(slow,)) as (
        provider,
        _,
    ):
        try:
            provider.execute_tool("python", {"code": "memo['kept'] = 123"})
            timed_out = provider.execute_tool(
                "python", {"code": "memo['kept'] = 999\nwhile True:\n    pass\n"}
            )
            assert timed_out.data["timed_out"] is True
            assert timed_out.data["memo"] == {"kept": 123}
            assert provider.memo == {"kept": 123}

            provider._timeout_s = 5.0
            holder: dict = {}
            worker = threading.Thread(
                target=lambda: holder.setdefault(
                    "res",
                    provider.execute_tool(
                        "python", {"code": "memo['kept'] = 777\nrobo.slow()\n"}
                    ),
                )
            )
            worker.start()
            assert entered.wait(timeout=5.0)
            timer = threading.Timer(0.1, release.set)
            timer.daemon = True
            timer.start()
            try:
                provider.cancel_active_and_wait()
            finally:
                timer.cancel()
                release.set()
            worker.join(timeout=5.0)

            assert holder["res"].data["interrupted"] is True
            assert holder["res"].data["memo"] == {"kept": 123}
            assert provider.memo == {"kept": 123}

            provider.resume_calls()
            assert (
                provider.execute_tool("python", {"code": "print(memo['kept'])"}).data[
                    "stdout"
                ]
                == "123\n"
            )
        finally:
            release.set()


def test_memo_commits_on_finish_and_records_memo_error_when_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _provider_ctx(tmp_path / "ok", monkeypatch) as (provider, _):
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
        cell_2 = _cell_json(tmp_path / "ok", 2)
        assert cell_2["finished"] is True and cell_2["memo"] == {
            "step": 2,
            "done": True,
        }

    with _provider_ctx(tmp_path / "bad", monkeypatch) as (provider, _):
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
        cell_2 = _cell_json(tmp_path / "bad", 2)
        assert cell_2["outcome"] == CellOutcome.TERMINATED.value
        assert cell_2["memo"] == {"kept": 1}
        assert "memo_error" in cell_2


def test_code_policy_tools_memo_returns_defensive_copy_and_runner_returns_memo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _provider_ctx(tmp_path, monkeypatch) as (provider, _):
        provider.execute_tool("python", {"code": "memo['items'] = [1, {'nested': 2}]"})
        snapshot = provider.memo
        snapshot["injected"] = "bad"
        snapshot["items"].append(999)
        snapshot["items"][1]["nested"] = 999
        assert provider.memo == {"items": [1, {"nested": 2}]}
        assert _cell_json(tmp_path, 1)["memo"] == {"items": [1, {"nested": 2}]}

    runner = CellRunner(tools=[], workspace=tmp_path / "runner")
    res = runner.execute(
        "memo['x'] = 10",
        dispatch=lambda *_: {},
        memo={"prev": 1},
        timeout_s=5.0,
        max_calls=10,
    )
    assert res.outcome is CellOutcome.COMPLETED
    assert res.memo == {"prev": 1, "x": 10}


@pytest.mark.parametrize(
    ("code", "expected_outcome", "expected_memo", "expect_exc_type", "memo_err"),
    [
        (
            "memo['target'] = str\n"
            "try:\n    _snapshot_memo\n    memo['has_helper'] = True\n"
            "except NameError:\n    memo['has_helper'] = False\n",
            CellOutcome.COMPLETED,
            {"kept": 1, "target": "mug", "has_helper": False},
            None,
            False,
        ),
        (
            "memo['fn'] = lambda: 1\n",
            CellOutcome.EXCEPTION,
            {"kept": 1},
            "TypeError",
            False,
        ),
        (
            "memo['done'] = str\nrobo.finish(status='success', summary='ok')\n",
            CellOutcome.TERMINATED,
            {"kept": 1, "done": "mug"},
            None,
            False,
        ),
        (
            "memo['fn'] = lambda: 1\nrobo.finish(status='success', summary='ok')\n",
            CellOutcome.TERMINATED,
            {"kept": 1},
            None,
            True,
        ),
    ],
)
def test_shadowed_builtins_do_not_break_memo_snapshot_or_extract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    expected_outcome: CellOutcome,
    expected_memo: dict,
    expect_exc_type: str | None,
    memo_err: bool,
) -> None:
    with _provider_ctx(tmp_path, monkeypatch) as (provider, _):
        provider.execute_tool("python", {"code": "memo['kept'] = 1"})
        res = provider.execute_tool("python", {"code": _SHADOW_BUILTINS + code})
        assert provider.memo == expected_memo
        cell_2 = _cell_json(tmp_path, 2)
        assert cell_2["outcome"] == expected_outcome.value
        assert cell_2["memo"] == expected_memo
        if expect_exc_type is not None:
            assert res.data["exception"]["type"] == expect_exc_type
        if memo_err:
            assert cell_2["memo_error"].startswith("TypeError:")
        elif expected_outcome is CellOutcome.TERMINATED:
            assert res.data == {"_finish": True, "status": "success", "summary": "ok"}
