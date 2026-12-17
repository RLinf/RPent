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

"""Shared fixtures and fakes for stateless planner driver unit tests."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.strategy import Request
from rpent.planner.stateless._types import BackendTurnResult
from rpent.planner.stateless.gate import _ToolGate
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import init_output_dir

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def unsandboxed_sandbox_env(workspace: Path) -> Any:
    """Run ``rpent.code_policy.worker`` directly without nono/prctl for cross-platform CPU tests."""
    from rpent.code_policy.sandbox import SandboxEnv

    scratch = Path(workspace).resolve() / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return SandboxEnv(
        command=(
            sys.executable,
            "-u",
            "-c",
            "import rpent.code_policy.worker as w; w._restrict_worker = lambda _pid: None; w.main()",
            str(os.getpid()),
            str(scratch),
        ),
        env=dict(os.environ),
        scratch=scratch,
        manifest=Path(workspace).resolve() / "nono.json",
    )


@pytest.fixture(autouse=True)
def _isolate_system_codex_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore host ``/etc/codex/*.toml`` files during offline unit tests."""
    monkeypatch.setattr(
        "rpent.planner.stateless.model_backends._codex_runtime._SYSTEM_CODEX_CONFIG_PATHS",
        (),
    )


@pytest.fixture
def unsandboxed_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Use direct Python subprocesses instead of nono and initialize output dir."""
    init_output_dir(tmp_path)
    monkeypatch.setattr(
        "rpent.code_policy.runtime.prepare_sandbox", unsandboxed_sandbox_env
    )
    return tmp_path


class DummyRobotToolkit(Toolkit):
    """Minimal deterministic robot toolkit for stateless driver tests."""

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
) -> StatelessCodePolicyTools:
    """Construct a ``StatelessCodePolicyTools`` around ``robot`` (or a fresh dummy)."""
    return StatelessCodePolicyTools(
        robot if robot is not None else DummyRobotToolkit(),
        output_dir=tmp_path,
        timeout_s=timeout_s,
        max_calls=max_calls,
        include_images=include_images,
    )


class ScriptedBackend:
    """Configurable async ``Backend`` stub for ``StatelessPlanner`` unit tests."""

    transport_name = "api"
    submission_tool_name = "python"
    model_name = "scripted-model"

    def __init__(
        self,
        turns: list[BackendTurnResult | Callable[..., Any]],
        *,
        aclose_error: Exception | None = None,
    ) -> None:
        self._turns = list(turns)
        self._aclose_error = aclose_error
        self.requests_seen: list[Request] = []
        self.timeouts_seen: list[float | None] = []
        self.cancelled = False
        self.closed = False
        self.trace_stats: dict[str, Any] | None = None

    def extra_stats(self) -> dict[str, Any]:
        return {"codex_trace": self.trace_stats} if self.trace_stats is not None else {}

    def adapt_system_prompt(self, system_prompt: str) -> str:
        return system_prompt

    def attach_capture(self, env_state: Any, conversation_id: str) -> None:
        return None

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        self.requests_seen.append(request)
        self.timeouts_seen.append(timeout_s)
        if not self._turns:
            return BackendTurnResult(status="no_code")
        item = self._turns.pop(0)
        if callable(item):
            res = item(request=request, tools=tools, timeout_s=timeout_s)
            if asyncio.iscoroutine(res):
                res = await res
            return res
        if item.code is not None and item.status == "completed":
            tools._submit_python({"code": item.code})
        return item

    def cancel(self) -> None:
        self.cancelled = True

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
