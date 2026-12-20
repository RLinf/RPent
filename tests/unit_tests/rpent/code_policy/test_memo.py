# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for transactional cross-cell ``memo`` persistence in code policy."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from rpent.code_policy.runtime import MAX_MEMO_BYTES, CellOutcome
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

_SHADOW_BUILTINS = (
    'str = "mug"\ndict = {}\ntype = 1\nisinstance = None\njson = 123\nTypeError = 999\n'
)


@contextmanager
def _provider_ctx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    timeout_s: float = 5.0,
) -> Iterator[CodePolicyTools]:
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
    provider = CodePolicyTools(robot, output_dir=tmp_path, timeout_s=timeout_s)
    try:
        yield provider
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
    with _provider_ctx(tmp_path, monkeypatch) as provider:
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
                    "memo = {'a': 2, 'root': int(math.sqrt(49)), 'arr': [1, {'nested': 2}]}\n"
                )
            },
        )
        expected = {"a": 2, "root": 7, "arr": [1, {"nested": 2}]}
        assert second.data["exception"] is None
        assert second.data["memo"] == expected
        assert provider.memo == expected

        # provider.memo returns a defensive copy.
        snapshot = provider.memo
        snapshot["injected"] = "bad"
        snapshot["arr"].append(999)
        snapshot["arr"][1]["nested"] = 999
        assert provider.memo == expected
        assert _cell_json(tmp_path, 2)["memo"] == expected

        third = provider.execute_tool(
            "python", {"code": "print(memo['a'], memo['root'], memo['arr'])"}
        )
        assert third.data["stdout"] == "2 7 [1, {'nested': 2}]\n"
        assert third.data["memo"] == expected


@pytest.mark.parametrize(
    ("bad_code", "expected_exceptions"),
    [
        ("memo['a'] = 99\n1 / 0\n", ("ZeroDivisionError",)),
        ("memo = [1, 2]\n", ("TypeError",)),
        ("memo[1] = 'x'\n", ("TypeError",)),
        ("memo['fn'] = lambda: 1\n", ("TypeError",)),
        ("memo['bad'] = float('nan')\n", ("ValueError",)),
        ("memo['self'] = memo\n", ("ValueError", "RecursionError")),
        (f"memo['big'] = 'x' * {MAX_MEMO_BYTES}\n", ("ValueError",)),
    ],
)
def test_memo_rolls_back_on_exception_and_invalid_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_code: str,
    expected_exceptions: tuple[str, ...],
) -> None:
    baseline = {"a": 1, "nested": {"k": 2}}
    with _provider_ctx(tmp_path, monkeypatch) as provider:
        provider.execute_tool(
            "python", {"code": "memo['a'] = 1\nmemo['nested'] = {'k': 2}"}
        )
        failed = provider.execute_tool("python", {"code": bad_code})
        assert failed.data["exception"]["type"] in expected_exceptions
        assert failed.data["memo"] == baseline
        assert provider.memo == baseline
        assert _cell_json(tmp_path, 2)["memo"] == baseline
        assert (
            provider.execute_tool("python", {"code": "print(memo)"}).data["stdout"]
            == f"{baseline!r}\n"
        )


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
            "memo['bad'] = lambda: 1\n"
            "try:\n"
            "    robo.finish(status='success', summary='ok')\n"
            "except Exception:\n"
            "    memo['swallowed'] = True\n",
            CellOutcome.TERMINATED,
            {"kept": 1},
            None,
            True,
        ),
    ],
)
def test_memo_commit_and_finish_with_shadowed_builtins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    expected_outcome: CellOutcome,
    expected_memo: dict,
    expect_exc_type: str | None,
    memo_err: bool,
) -> None:
    with _provider_ctx(tmp_path, monkeypatch) as provider:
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
            assert res.data == {"_finish": True, "status": "success", "summary": "ok"}
        elif expected_outcome is CellOutcome.TERMINATED:
            assert cell_2["finished"] is True
            assert res.data == {"_finish": True, "status": "success", "summary": "ok"}
