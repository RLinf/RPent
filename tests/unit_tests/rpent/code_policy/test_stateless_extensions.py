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

"""Unit tests for CodePolicyTools hooks and StatelessCodePolicyTools extensions."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


@pytest.fixture(autouse=True)
def _patch_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)


class _DemoToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=EnvState(root), memory=None
        )
        self.steps = 0
        self.add_tools(
            (self.observe, self.move_step, self.uncertain_move, self.raw_payload)
        )
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        return ToolResult(data={"state": {"step": self.steps}}, images=[b"fake-png"])

    @tool
    def move_step(self, delta: float) -> ToolResult:
        self.steps += 1
        return ToolResult(
            data={"result": {"delta": delta}, "state": {"step": self.steps}}
        )

    @tool
    def uncertain_move(self) -> ToolResult:
        return ToolResult(data={"ok": False}, execution_uncertain=True)

    @tool(readonly=True)
    def raw_payload(self) -> ToolResult:
        return ToolResult(data={"__ndarray__": "literal", "shape": [2]})

    @tool
    def finish(self, status: str, summary: str = "") -> ToolResult:
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish_requested",
            }
        )


def _stateless(
    tmp_path: Path, max_calls: int = 2
) -> tuple[_DemoToolkit, StatelessCodePolicyTools]:
    robot = _DemoToolkit(tmp_path / "r")
    return robot, StatelessCodePolicyTools(
        robot, output_dir=tmp_path, timeout_s=10.0, max_calls=max_calls
    )


def test_exclude_tools_and_host_dispatch(tmp_path: Path) -> None:
    _, policy = _stateless(tmp_path)
    with closing(policy):
        assert {t.name for t in policy.robot_tools()} == {
            "move_step",
            "uncertain_move",
            "raw_payload",
            "finish",
        }
        assert policy.has_underlying_tool("observe") and not policy.has_underlying_tool(
            "missing"
        )
        obs = policy.execute_host_tool("observe")
        assert obs.data["state"]["step"] == 0 and obs.images == [b"fake-png"]
        assert (
            policy.execute_tool("python", {"code": "robo.observe()"}).data["exception"][
                "type"
            ]
            == "AttributeError"
        )


def test_finish_terminates_cell_and_records_receipts(tmp_path: Path) -> None:
    robot, policy = _stateless(tmp_path)
    with closing(policy):
        r1 = policy.execute_tool(
            "python",
            {"code": "assert robo.move_step(delta=0.2)['result']['delta'] == 0.2"},
        )
        assert r1.data["exception"] is None and [
            c["tool"] for c in policy.last_cell_calls
        ] == ["move_step"]
        code = "try:\n    robo.finish(status='success')\nexcept Exception:\n    pass\nrobo.move_step(delta=9)"
        r2 = policy.execute_tool("python", {"code": code})
        assert (
            r2.data["_finish"] is True
            and robot.steps == 1
            and len(policy.last_cell_calls) == 1
        )


def test_ordinary_code_policy_keeps_mainline_surface(tmp_path: Path) -> None:
    with closing(
        CodePolicyTools(
            _DemoToolkit(tmp_path / "r"), output_dir=tmp_path, timeout_s=10.0
        )
    ) as ordinary:
        for attr in ("last_cell_calls", "last_cell_result", "finish_result"):
            assert not hasattr(ordinary, attr)
        assert (
            ordinary.execute_tool(
                "python", {"code": "robo.uncertain_move()"}
            ).execution_uncertain
            is False
        )


def test_ordinary_code_policy_preserves_data_variable_and_raw_dict(
    tmp_path: Path,
) -> None:
    with closing(
        CodePolicyTools(
            _DemoToolkit(tmp_path / "r"), output_dir=tmp_path, timeout_s=10.0
        )
    ) as ordinary:
        assert (
            ordinary.execute_tool("python", {"code": "data = {'k': 1}"}).data[
                "exception"
            ]
            is None
        )
        res = ordinary.execute_tool(
            "python",
            {
                "code": (
                    "assert data['k'] == 1\n"
                    "assert robo.raw_payload() == {'__ndarray__': 'literal', 'shape': [2]}"
                )
            },
        )
        assert res.data["exception"] is None


def test_call_limit_records_last_cell_result(tmp_path: Path) -> None:
    robot, policy = _stateless(tmp_path, max_calls=1)
    with closing(policy):
        res = policy.execute_tool(
            "python", {"code": "robo.move_step(delta=1)\nrobo.move_step(delta=2)"}
        )
        assert (
            res.data["exception"]["type"] == "RuntimeError"
            and "act_call_limit_reached" not in res.data
        )
        assert (
            policy.last_cell_result
            and policy.last_cell_result["act_call_limit_reached"] is True
        )
        assert robot.steps == 1 and policy.namespace_epoch == 0


def test_cancel_bumps_namespace_epoch_and_clears_receipt(tmp_path: Path) -> None:
    _, policy = _stateless(tmp_path)
    with closing(policy):
        assert (
            policy.execute_tool("python", {"code": "x = 1"}).data["exception"] is None
        )
        policy.cancel_active_and_wait()
        assert policy.namespace_epoch == 1
        cancelled = policy.execute_tool("python", {"code": "robo.move_step(delta=1)"})
        assert (
            cancelled.data.get("code") == "tool_cancelled"
            and policy.last_cell_calls == []
            and policy.last_cell_result is None
        )


@pytest.mark.parametrize(
    ("terminated", "truncated", "hint"),
    [(True, False, "success"), (False, True, "failure")],
)
def test_terminal_gate_blocks_motion_and_allows_finish(
    tmp_path: Path, terminated: bool, truncated: bool, hint: str
) -> None:
    robot, policy = _stateless(tmp_path, max_calls=8)
    with robot.state.record_step(
        state={"step": 1}, terminated=terminated, truncated=truncated
    ):
        pass
    with closing(policy):
        res = policy.execute_tool(
            "python", {"code": "r = robo.move_step(delta=1.0)\nassert 'error' in r"}
        )
        assert res.execution_uncertain is False and robot.steps == 0
        assert f"status={hint!r}" in policy.last_cell_calls[0]["result"]["error"]
        fin = policy.execute_tool("python", {"code": f"robo.finish(status={hint!r})"})
        assert fin.data["_finish"] is True and fin.data["status"] == hint


def test_uncertain_tool_propagates_execution_uncertain(tmp_path: Path) -> None:
    _, policy = _stateless(tmp_path, max_calls=8)
    with closing(policy):
        assert (
            policy.execute_tool(
                "python", {"code": "robo.uncertain_move()"}
            ).execution_uncertain
            is True
        )
