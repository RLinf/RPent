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

"""Shared fixtures and fakes for ``codex_lento`` planner unit tests."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.cancel import InternalCancelError, PlannerCancelController
from rpent.planner.codex_lento.codex_runtime import (
    DEFAULT_CODEX_LENTO_EFFORT,
    SUBMISSION_TOOL_NAME,
)
from rpent.planner.codex_lento.gate import _ToolGate
from rpent.planner.codex_lento.policy_tools import CodexLentoCodePolicyTools
from rpent.planner.codex_lento.retry import CodexTurnResult
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import init_output_dir

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture(autouse=True)
def _isolate_system_codex_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore host ``/etc/codex/*.toml`` files during offline unit tests."""
    monkeypatch.setattr(
        "rpent.planner.codex_lento.codex_runtime._SYSTEM_CODEX_CONFIG_PATHS",
        (),
    )


@pytest.fixture
def unsandboxed_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Initialize output dir and logging directory for cross-platform CPU tests."""
    from rpent.utils import logging as logging_module

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    init_output_dir(tmp_path)
    return tmp_path


class DummyRobotToolkit(Toolkit):
    """Minimal deterministic robot toolkit for Codex Lento planner tests."""

    _capture_observations = False

    def __init__(
        self,
        *,
        state: Any = None,
        with_observe: bool = True,
        with_view_env_state: bool = False,
        observe_hook: Callable[[], ToolResult] | None = None,
        move_hook: Callable[[float], ToolResult] | None = None,
    ) -> None:
        self.moves: list[float] = []
        self.observe_calls = 0
        self._observe_hook = observe_hook
        self._move_hook = move_hook
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=state, memory=None
        )
        self.add_tool(self.move)
        self.add_tool(self.finish)
        if with_observe:
            self.add_tool(self.observe)
        if with_view_env_state:
            self.add_tool(self.view_env_state)

    def _register_common_tools(self) -> None:
        return None

    @tool
    def move(self, dx: float = 0.1) -> ToolResult:
        """Move by dx."""
        self.moves.append(dx)
        if self._move_hook is not None:
            return self._move_hook(dx)
        return ToolResult(data={"pos": round(sum(self.moves), 4)})

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return current position and one camera image."""
        self.observe_calls += 1
        if self._observe_hook is not None:
            return self._observe_hook()
        return ToolResult(
            data={
                "pos": round(sum(self.moves), 4),
                "step": len(self.moves),
                "images": [{"camera": "front"}],
            },
            images=[TINY_PNG],
        )

    @tool(readonly=True)
    def view_env_state(self) -> ToolResult:
        """Return summary state."""
        return ToolResult(data={"pos": round(sum(self.moves), 4)})

    @tool
    def finish(self, status: str = "done", summary: str = "ok") -> ToolResult:
        """Finish the task."""
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})


def make_policy_tools(
    tmp_path: Path,
    robot: Toolkit | None = None,
    *,
    timeout_s: float = 30.0,
    max_calls: int = 16,
    include_images: bool = True,
) -> CodexLentoCodePolicyTools:
    """Construct a ``CodexLentoCodePolicyTools`` around ``robot`` (or a fresh dummy)."""
    return CodexLentoCodePolicyTools(
        robot if robot is not None else DummyRobotToolkit(),
        output_dir=tmp_path,
        timeout_s=timeout_s,
        max_calls=max_calls,
        include_images=include_images,
    )


class ScriptedRuntime:
    """Configurable async runtime stub for ``CodexLentoPlanner`` unit tests."""

    submission_tool_name = SUBMISSION_TOOL_NAME
    model = "scripted-model"
    model_name = "scripted-model"
    reasoning_effort = DEFAULT_CODEX_LENTO_EFFORT
    sandbox = "read-only"

    def __init__(
        self,
        turns: list[CodexTurnResult | Callable[..., Any]],
        *,
        aclose_error: Exception | None = None,
    ) -> None:
        self._turns = list(turns)
        self._aclose_error = aclose_error
        self.system_prompts_seen: list[str | None] = []
        self.turn_inputs_seen: list[list[dict[str, Any]]] = []
        self.timeouts_seen: list[float | None] = []
        self.cancelled = False
        self.closed = False
        self._cancel_controller = PlannerCancelController()
        self.trace_stats: dict[str, Any] | None = None

    def extra_stats(self) -> dict[str, Any]:
        return {"codex_trace": self.trace_stats} if self.trace_stats is not None else {}

    def attach_capture(self, env_state: Any, conversation_id: str) -> None:
        return None

    async def submit_turn(
        self,
        *,
        system_prompt: str | None,
        turn_input: Sequence[dict[str, Any]],
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> CodexTurnResult:
        entries = list(turn_input)
        self.system_prompts_seen.append(system_prompt)
        self.turn_inputs_seen.append(entries)
        self.timeouts_seen.append(timeout_s)
        if not self._turns:
            return CodexTurnResult(status="no_code")
        item = self._turns.pop(0)
        if callable(item):

            async def _invoke_item() -> CodexTurnResult:
                res = item(
                    system_prompt=system_prompt,
                    turn_input=entries,
                    tools=tools,
                    timeout_s=timeout_s,
                )
                if asyncio.iscoroutine(res):
                    res = await res
                return res

            try:
                return await self._cancel_controller.run(_invoke_item())
            except InternalCancelError:
                return CodexTurnResult(status="cancelled", error="cancelled")
        if item.code is not None and item.status == "completed":
            tools._submit_python({"code": item.code})
        return item

    def cancel(self) -> None:
        self.cancelled = True
        self._cancel_controller.cancel_internal("cancelled")

    async def aclose(self) -> None:
        self.closed = True
        if self._aclose_error is not None:
            raise self._aclose_error


def install_fake_codex(
    monkeypatch: pytest.MonkeyPatch,
    turn_factory: Callable[[Any, dict[str, Any]], Any],
    *,
    close_hook: Callable[[], Any] | None = None,
    thread_start_hook: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, list[Any]]:
    """Install a lightweight fake ``openai_codex`` SDK into ``sys.modules``."""
    recorded: dict[str, list[Any]] = {
        "configs": [],
        "thread_starts": [],
        "turns": [],
        "interrupts": [],
        "closes": [],
    }

    class _FakeThread:
        id = "thread-test"

        async def turn(self, turn_input: Any, **kwargs: Any) -> Any:
            recorded["turns"].append((turn_input, kwargs))
            return turn_factory(turn_input, kwargs)

    class _FakeCodex:
        def __init__(self, cfg: Any) -> None:
            recorded["configs"].append(cfg)

        async def thread_start(self, **kwargs: Any) -> Any:
            recorded["thread_starts"].append(kwargs)
            if thread_start_hook is not None:
                res = thread_start_hook(kwargs)
                if asyncio.iscoroutine(res):
                    return await res
                return res
            return _FakeThread()

        async def close(self) -> None:
            recorded["closes"].append(True)
            if close_hook is not None:
                res = close_hook()
                if asyncio.iscoroutine(res):
                    await res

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

    @dataclass
    class _FakeLocalImageInput:
        path: str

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
        LocalImageInput=_FakeLocalImageInput,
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
    return recorded


def make_mcp_completed_event(code: str, *, item_id: str = "item_1") -> Any:
    """Build a synthetic Codex ``item/completed`` event for an accepted ``python`` call."""
    return types.SimpleNamespace(
        method="item/completed",
        payload={
            "item": {
                "type": "mcpToolCall",
                "id": item_id,
                "server": "rpent",
                "tool": "python",
                "status": "completed",
                "arguments": json.dumps({"code": code}),
            }
        },
    )
