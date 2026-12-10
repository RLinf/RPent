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

"""Shared offline fakes and fixtures for stateless planner unit tests."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rpent.dashboard.events import DashboardEvent, NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.planner.base import PlannerResult
from rpent.planner.stateless.contracts import BackendTurnResult, TurnImage
from rpent.planner.stateless.history import FULL_FEEDBACK_LAYOUT
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

HEADER = (
    f"FULL_FEEDBACK {FULL_FEEDBACK_LAYOUT}\n"
    "Prior cells and their complete ACT receipts, in execution order:\n"
)
CURRENT = "CURRENT_CONTEXT (latest state, limits and budget):\n"


@pytest.fixture(autouse=True)
def _patch_logging_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    for k in ("ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)


def parse_full_feedback(text: str) -> dict[str, Any]:
    assert text.startswith(HEADER) and CURRENT in text
    history, current = text[len(HEADER) :].split(CURRENT, 1)
    events = [json.loads(line) for line in history.split("\n") if line]
    result = json.loads(current)
    result["session_history"] = [e["cell"] for e in events]
    result["state"]["step_feedback"] = [a for e in events for a in e["act_feedback"]]
    return result


class RecordingSink:
    def __init__(self) -> None:
        self.events: list[DashboardEvent] = []

    def emit(self, event: DashboardEvent) -> None:
        self.events.append(event)


class FakeBackend:
    """Scripted offline ``StatelessBackend`` recording every submitted turn."""

    transport_name, model_name = "api", "fake-v1"

    def __init__(
        self, turns: list[BackendTurnResult], *, close_error: Exception | None = None
    ) -> None:
        self._turns, self._close_error = list(turns), close_error
        self.calls: list[dict[str, Any]] = []
        self.cancelled, self.closed = threading.Event(), False

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: list[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        self.calls.append(
            {
                "turn": turn,
                "next_cell_index": next_cell_index,
                "system_prompt": system_prompt,
                "user_text": user_text,
                "context": parse_full_feedback(user_text),
                "images": list(images),
                "timeout_s": timeout_s,
            }
        )
        return self._turns.pop(0)

    def cancel(self) -> None:
        self.cancelled.set()

    def close(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error


class FakeRobotToolkit(Toolkit):
    """Minimal robot toolkit with ``observe``, ``ground``, ``move_pose``, ``finish``."""

    _capture_observations = False

    def __init__(self, root: Path, *, observe_error: str | None = None) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=EnvState(root), memory=None
        )
        self.step = self.observe_calls = 0
        self.observe_error = observe_error
        self.add_tools((self.observe, self.ground, self.move_pose))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        self.observe_calls += 1
        if self.observe_error:
            return ToolResult(data={"error": self.observe_error})
        oid = f"obs_{self.observe_calls:03d}"
        imgs = [{"camera": c, "observation_id": oid} for c in ("front", "hand")]
        pngs = [
            f"\x89PNG-{c[0]}-{self.observe_calls}".encode() for c in ("front", "hand")
        ]
        return ToolResult(
            data={"state": {"observation_id": oid, "step": self.step}, "images": imgs},
            images=pngs,
        )

    @tool(readonly=True)
    def ground(self, pixel_xy: list[int]) -> ToolResult:
        return ToolResult(
            data={
                "result": {"status": "completed", "pixel_xy": pixel_xy},
                "state": {"step": self.step},
            }
        )

    @tool
    def move_pose(self, xyz: list[float]) -> ToolResult:
        self.step += 1
        return ToolResult(
            data={
                "result": {"status": "completed", "xyz": xyz},
                "state": {"step": self.step},
            }
        )

    @tool(readonly=True)
    def finish(self, status: str, summary: str = "") -> ToolResult:
        return ToolResult(
            data={
                "result": {"status": "completed", "summary": summary},
                "state": {"step": self.step},
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "native_task_success",
            }
        )


def make_fake_policy(
    root: Path, *, observe_error: str | None = None, **kw: Any
) -> tuple[FakeRobotToolkit, StatelessCodePolicyTools]:
    robot = FakeRobotToolkit(root / "robot", observe_error=observe_error)
    return robot, StatelessCodePolicyTools(
        robot, output_dir=root / "policy", exclude_tools=("observe",), **kw
    )


def bind_inprocess_executor(
    policy: StatelessCodePolicyTools,
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[str, int], dict[str, Any]],
) -> None:
    n = 0

    def fake_execute(code: str, *, timeout_s: float) -> dict[str, Any]:
        del timeout_s
        nonlocal n
        n += 1
        base = {
            "stdout": f"PRIVATE_STDOUT_CELL_{n}\n",
            "stderr": f"PRIVATE_STDERR_CELL_{n}\n",
            "exception": None,
            "cell": n,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "elapsed_s": 0.05,
        }
        return {**base, **handler(code, n)}

    monkeypatch.setattr(policy._session, "execute", fake_execute)


def finalize_libero(
    out: Path, res: PlannerResult, *, env_success: bool = False
) -> dict[str, Any]:
    from robots.libero.result import finalize_libero_result

    ctx = RunFinalizationContext(
        output_dir=out,
        robot_name="libero",
        task_desc={"suite": "libero_object", "task": 0, "seed": 0},
        environment_success=env_success,
        environment_metrics={},
        agent_error=res.error,
        elapsed_s=1.0,
        planner="api",
        model="fake",
        reasoning_effort="high",
        max_turns=10,
        planner_timeout_s=None,
        finish_result=res.finish_result,
        stats=res.stats,
        stop_info=res.stop_info,
        stop_reason=res.stop_reason,
    )
    return json.loads(finalize_libero_result(ctx).read_text(encoding="utf-8"))
