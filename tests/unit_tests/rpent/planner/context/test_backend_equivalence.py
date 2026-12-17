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

"""End-to-end equivalence of ``ReconstructedHistoryStrategy`` across API and Codex backends."""

from __future__ import annotations

import json
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.reconstructed_history import ReconstructedHistoryStrategy
from rpent.planner.stateless.model_backends.api import ApiBackend
from rpent.planner.stateless.model_backends.codex import CodexTextBackend
from rpent.planner.stateless.planner import StatelessPlanner
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import init_output_dir


class _EquivRobotToolkit(Toolkit):
    _capture_observations = False

    def __init__(self) -> None:
        self.steps: list[int] = []
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=None, memory=None
        )
        self.add_tool(self.step)
        self.add_tool(self.observe)
        self.add_tool(self.finish)

    def _register_common_tools(self) -> None:
        return None

    @tool
    def step(self, delta: int) -> ToolResult:
        """Advance state by delta."""
        self.steps.append(delta)
        return ToolResult(data={"sum": sum(self.steps)})

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return current sum."""
        return ToolResult(data={"sum": sum(self.steps), "count": len(self.steps)})

    @tool
    def finish(self, status: str, summary: str) -> ToolResult:
        """Finish the task."""
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})


def _make_scripted_api_model(cells: list[str]) -> FunctionModel:
    idx = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal idx
        code = cells[min(idx, len(cells) - 1)]
        idx += 1
        return ModelResponse(
            parts=[
                TextPart(content=f"step {idx}"),
                PydanticToolCallPart(
                    tool_name="python", args={"code": code}, tool_call_id=f"c{idx}"
                ),
            ]
        )

    return FunctionModel(_fn)


def _install_scripted_codex(
    monkeypatch: pytest.MonkeyPatch,
    cells: list[str],
    backend: CodexTextBackend,
) -> None:
    turn_idx = 0

    class _FakeTurn:
        def __init__(self, code: str) -> None:
            self._code = code

        async def interrupt(self) -> None:
            return None

        async def stream(self):
            # Deliver the cell through the backend's real _BridgeToolkit -> _ToolGate!
            res = backend._mcp._toolkit.execute_tool("python", {"code": self._code})
            assert res.data.get("accepted") is True
            yield types.SimpleNamespace(
                method="item/completed",
                payload={
                    "item": {
                        "type": "mcpToolCall",
                        "id": f"mcp_{turn_idx}",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": json.dumps({"code": self._code}),
                    }
                },
            )
            yield types.SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        id = "thread-equiv"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            nonlocal turn_idx
            code = cells[min(turn_idx, len(cells) - 1)]
            turn_idx += 1
            return _FakeTurn(code)

    class _FakeCodex:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    @dataclass
    class _FakeCodexConfig:
        config_overrides: tuple[str, ...] = ()
        cwd: str = ""
        env: dict[str, str] | None = None
        experimental_api: bool = True
        codex_bin: str | None = None

    @dataclass
    class _FakeTextInput:
        text: str

    @dataclass
    class _FakeImageInput:
        url: str

    fake_v2 = types.SimpleNamespace(
        ReasoningEffort=types.SimpleNamespace(
            none="none", low="low", medium="medium", high="high", xhigh="xhigh"
        )
    )
    fake_sdk = types.SimpleNamespace(
        __version__="0.0.0-test",
        AsyncCodex=_FakeCodex,
        CodexConfig=_FakeCodexConfig,
        TextInput=_FakeTextInput,
        ImageInput=_FakeImageInput,
        ApprovalMode=types.SimpleNamespace(deny_all="deny_all"),
        Sandbox=types.SimpleNamespace(
            read_only="read-only",
            workspace_write="workspace-write",
            full_access="full-access",
        ),
        generated=types.SimpleNamespace(v2_all=fake_v2),
    )
    monkeypatch.setitem(sys.modules, "openai_codex", fake_sdk)
    monkeypatch.setitem(sys.modules, "openai_codex.generated", fake_sdk.generated)
    monkeypatch.setitem(sys.modules, "openai_codex.generated.v2_all", fake_v2)


def test_reconstructed_history_equivalence_across_api_and_codex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    init_output_dir(tmp_path)
    monkeypatch.setattr(
        "rpent.code_policy.runtime.worker_command",
        lambda scratch: (
            [
                sys.executable,
                "-u",
                "-c",
                "import rpent.code_policy.worker as w; w._restrict_worker = lambda _pid: None; w.main()",
                str(os.getpid()),
                str(scratch),
            ],
            dict(os.environ),
        ),
    )
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "empty_codex_home"))
    cells = [
        "robo.step(delta=2)",
        "robo.finish(status='done', summary='reached 2')",
    ]

    api_robot = _EquivRobotToolkit()
    api_tools = StatelessCodePolicyTools(api_robot, output_dir=tmp_path / "api")
    try:
        api_driver = StatelessPlanner(
            ApiBackend(model=_make_scripted_api_model(cells), reasoning_effort="none"),
            strategy=ReconstructedHistoryStrategy(),
        )
        api_res = api_driver.solve(
            system_prompt="System.",
            user_message="Add 2 and finish.",
            toolkit=api_tools,
            max_turns=5,
        )
    finally:
        api_tools.close()

    codex_robot = _EquivRobotToolkit()
    codex_tools = StatelessCodePolicyTools(codex_robot, output_dir=tmp_path / "codex")
    codex_backend = CodexTextBackend(cwd=tmp_path / "codex_cwd")
    _install_scripted_codex(monkeypatch, cells, codex_backend)
    try:
        codex_driver = StatelessPlanner(
            codex_backend, strategy=ReconstructedHistoryStrategy()
        )
        codex_res = codex_driver.solve(
            system_prompt="System.",
            user_message="Add 2 and finish.",
            toolkit=codex_tools,
            max_turns=5,
        )
    finally:
        codex_tools.close()

    assert api_robot.steps == codex_robot.steps == [2]
    assert (
        api_res.finish_result
        == codex_res.finish_result
        == {
            "_finish": True,
            "status": "done",
            "summary": "reached 2",
        }
    )
    assert api_res.stop_reason == codex_res.stop_reason == "finish"
    assert api_res.stats["cells_executed"] == codex_res.stats["cells_executed"] == 2
    assert api_res.stats["act_calls"] == codex_res.stats["act_calls"] == 2
