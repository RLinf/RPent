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

"""End-to-end verification of the Python examples in custom_context_strategy.rst."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai import ToolCallPart as PydanticToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context import (
    Decision,
    ExecutionLimits,
    HistoryStore,
    TokenBudget,
    ToolCallPart,
    ToolResultPart,
    TurnContext,
)
from rpent.planner.driver.backends.api import ApiBackend
from rpent.planner.driver.driver import ContextDriver
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils import logging as logging_module

_REPO_ROOT = Path(__file__).resolve().parents[5]
_EN_DOC = (
    _REPO_ROOT / "docs/source-en/rst_source/development/custom_context_strategy.rst"
)
_ZH_DOC = (
    _REPO_ROOT / "docs/source-zh/rst_source/development/custom_context_strategy.rst"
)

_PYTHON_BLOCK_RE = re.compile(
    r"^(?P<indent>[ ]*)\.\. code-block:: python\s*\n\n(?P<body>(?:(?:(?P=indent)[ ]{3}.*)?\n)+)",
    re.MULTILINE,
)


def _extract_python_blocks(rst_path: Path) -> list[str]:
    text = rst_path.read_text(encoding="utf-8")
    return [
        textwrap.dedent(match.group("body")).strip()
        for match in _PYTHON_BLOCK_RE.finditer(text)
    ]


def _load_doc_strategy(class_name: str) -> tuple[type[Any], str]:
    blocks = _extract_python_blocks(_EN_DOC)
    for block in blocks:
        if f"class {class_name}" in block:
            ns: dict[str, Any] = {}
            exec(compile(block, str(_EN_DOC), "exec"), ns)
            return ns[class_name], block
    raise AssertionError(f"{class_name} not found in {_EN_DOC}")


class _DummyToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.add_tools((self.observe, self.finish))

    def _register_common_tools(self) -> None:
        return None

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        return ToolResult(data={"step": 0})

    @tool
    def finish(self, status: str = "success", summary: str = "done") -> ToolResult:
        return ToolResult(
            data={
                "_finish": True,
                "success": status == "success",
                "status": status,
                "summary": summary,
            }
        )


def _make_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_exec: Any = None,
) -> StatelessCodePolicyTools:
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(logging_module, "_output_dir", out_dir)
    policy = StatelessCodePolicyTools(
        _DummyToolkit(tmp_path / "robot"), output_dir=out_dir
    )
    cell_counter = 0

    def _exec(code: str, *, timeout_s: float) -> dict[str, Any]:
        nonlocal cell_counter
        del timeout_s
        cell_counter += 1
        if on_exec is not None:
            on_exec(policy, cell_counter, code)
        finished = "robo.finish" in code
        if finished:
            policy._finish_result = {
                "_finish": True,
                "success": True,
                "status": "success",
                "summary": "all done",
            }
        return {
            "cell": cell_counter,
            "namespace_epoch": getattr(policy._session, "namespace_epoch", 0),
            "stdout": "",
            "stderr": "",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "finished": finished,
        }

    policy._session.execute = _exec  # type: ignore[method-assign]
    return policy


def _build_recording_backend(
    cell_codes: list[str],
    recorded_messages: list[list[Any]],
) -> ApiBackend:
    turn_idx = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal turn_idx
        del info
        recorded_messages.append(list(messages))
        code = cell_codes[turn_idx]
        turn_idx += 1
        return ModelResponse(
            parts=[
                PydanticToolCallPart(
                    tool_name="python",
                    args={"code": code},
                    tool_call_id=f"api_call_{turn_idx}",
                )
            ],
            usage=RequestUsage(input_tokens=40, output_tokens=10),
        )

    return ApiBackend(model=FunctionModel(_fn))


def test_en_and_zh_docs_have_identical_python_examples() -> None:
    en_blocks = _extract_python_blocks(_EN_DOC)
    zh_blocks = _extract_python_blocks(_ZH_DOC)
    assert len(en_blocks) == 4
    assert en_blocks == zh_blocks


def test_sliding_window_doc_example_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy_cls, source = _load_doc_strategy("SlidingWindowStrategy")
    assert len(source.splitlines()) <= 40

    strategy = strategy_cls(k=1)
    cell_codes = [
        "alpha = 1\n",
        "beta = 2\n",
        'robo.finish(status="success", summary="all done")\n',
    ]
    recorded: list[list[Any]] = []
    policy = _make_policy(tmp_path, monkeypatch)

    try:
        driver = ContextDriver(
            _build_recording_backend(cell_codes, recorded),
            strategy=strategy,
            output_dir=tmp_path / "driver_out",
        )
        res = driver.solve(
            system_prompt="SYS",
            user_message="Run three cells and finish.",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    assert res.stats["cells_executed"] == 3
    assert len(recorded) == 3

    # On turn 3 with k=1, cell_1 is evicted and only cell_2 remains in history.
    turn3_messages = recorded[2]
    tool_call_codes = [
        part.args["code"]
        for msg in turn3_messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, PydanticToolCallPart)
    ]
    assert tool_call_codes == ["beta = 2\n"]

    # Verify on_tool_result directly: request_scene_reset or errors end turn, python continues.
    dummy_ctx = TurnContext(
        turn=1,
        task_prompt="t",
        system_prompt="s",
        events=HistoryStore(),
        observation="obs",
        namespace_epoch=0,
        namespace_vars=None,
        limits=ExecutionLimits(max_turns=5, code_timeout_s=30.0, code_max_calls=8),
        budget=TokenBudget(window=8000),
        extra_instruction=None,
    )
    py_call = ToolCallPart("c1", "python", {"code": "x = 1"})
    assert (
        strategy.on_tool_result(
            dummy_ctx,
            py_call,
            ToolResultPart("c1", "python", {"accepted": True}, is_error=False),
        )
        == Decision.CONTINUE
    )
    assert (
        strategy.on_tool_result(
            dummy_ctx,
            py_call,
            ToolResultPart("c1", "python", {"accepted": False}, is_error=True),
        )
        == Decision.END_TURN
    )
    reset_call = ToolCallPart("c2", "request_scene_reset", {})
    assert (
        strategy.on_tool_result(
            dummy_ctx,
            reset_call,
            ToolResultPart(
                "c2", "request_scene_reset", {"reset": True}, is_error=False
            ),
        )
        == Decision.END_TURN
    )


def test_namespace_inventory_doc_example_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy_cls, _ = _load_doc_strategy("NamespaceInventoryStrategy")
    strategy = strategy_cls(max_recent_cells=3)

    ns_state: dict[str, Any] = {"epoch": 0, "vars": ()}
    monkeypatch.setattr(
        StatelessCodePolicyTools,
        "namespace_epoch",
        property(lambda _self: ns_state["epoch"]),
    )
    monkeypatch.setattr(
        StatelessCodePolicyTools,
        "namespace_vars",
        property(lambda _self: ns_state["vars"]),
    )

    def _on_exec(_policy: StatelessCodePolicyTools, cell_idx: int, _code: str) -> None:
        if cell_idx == 1:
            ns_state["epoch"] = 1
            ns_state["vars"] = ("grasp_ok", "target_pos")

    cell_codes = [
        "target_pos = [0.1, 0.2, 0.3]\ngrasp_ok = True\n",
        'robo.finish(status="success", summary="done")\n',
    ]
    recorded: list[list[Any]] = []
    policy = _make_policy(tmp_path, monkeypatch, on_exec=_on_exec)

    try:
        driver = ContextDriver(
            _build_recording_backend(cell_codes, recorded),
            strategy=strategy,
            output_dir=tmp_path / "driver_out",
        )
        res = driver.solve(
            system_prompt="SYS",
            user_message="Inspect variables and finish.",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    assert res.stats["cells_executed"] == 2
    assert len(recorded) == 2

    turn2_user_texts = [
        str(part.content)
        for msg in recorded[1]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart)
    ]
    joined = "\n".join(turn2_user_texts)
    assert "namespace_epoch=1" in joined
    assert "grasp_ok, target_pos" in joined
