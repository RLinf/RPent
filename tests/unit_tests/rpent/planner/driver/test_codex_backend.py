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

"""Unit tests for ``CodexTextBackend`` and stateless Codex config isolation."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path

import pytest

from rpent.planner.context.strategy import Request
from rpent.planner.context.types import ImagePart, Item, TextPart
from rpent.planner.driver.backends._codex_runtime import (
    _reject_host_mcp_servers,
    build_stateless_codex_config,
)
from rpent.planner.driver.backends.codex import (
    CodexTextBackend,
    _flatten_request_to_turn_input,
)
from rpent.planner.driver.gate import _ToolGate

from .conftest import (
    TINY_PNG,
    install_fake_codex,
    make_mcp_completed_event,
    make_policy_tools,
)


def _sample_request() -> Request:
    return Request(
        system="System rules.",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("Task body."),
                    ImagePart(data=TINY_PNG, label="front"),
                ),
            ),
        ),
    )


def test_flatten_request_to_turn_input_handles_images_and_no_images() -> None:
    with_img = _flatten_request_to_turn_input(_sample_request(), no_images=False)
    assert with_img[0] == {"type": "text", "text": "Task body."}
    assert with_img[1] == {"type": "text", "text": "[front]"}
    assert with_img[2]["type"] == "image"
    assert with_img[2]["url"].startswith("data:image/png;base64,")

    no_img = _flatten_request_to_turn_input(_sample_request(), no_images=True)
    assert no_img == [{"type": "text", "text": "Task body."}]


def test_codex_config_isolation_rejects_host_mcp_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    cwd = tmp_path / "work"
    cwd.mkdir()

    # Clean host config builds isolated overrides with skip_host_skill_discovery.
    install_fake_codex(monkeypatch, lambda *a: None)
    cfg = build_stateless_codex_config(
        mcp_url="http://127.0.0.1:9999/mcp",
        base_url=None,
        api_key=None,
        cwd=str(cwd),
    )
    overrides = "\n".join(cfg.config_overrides)
    assert "features.shell_tool=false" in overrides
    assert "features.skip_host_skill_discovery=true" in overrides
    assert "http://127.0.0.1:9999/mcp" in overrides

    # Host config with active mcp_servers is rejected.
    (codex_home / "config.toml").write_text(
        '[mcp_servers.extra]\nurl = "http://localhost:1234"\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="extra mcp_servers"):
        _reject_host_mcp_servers(str(cwd))

    # Disabled [mcp_servers.rpent] is still rejected.
    (codex_home / "config.toml").write_text(
        "[mcp_servers.rpent]\nenabled = false\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match=r"\[mcp_servers\.rpent\]"):
        _reject_host_mcp_servers(str(cwd))


def test_codex_text_backend_happy_path_interrupts_after_accept(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home"))
    tools = make_policy_tools(unsandboxed_worker / "codex_ok")
    backend = CodexTextBackend(cwd=unsandboxed_worker / "cwd")
    interrupted = False

    class _Turn:
        async def interrupt(self) -> None:
            nonlocal interrupted
            interrupted = True

        async def stream(self):
            res = backend._mcp._toolkit.execute_tool("python", {"code": "x = 42"})
            assert res.data["accepted"] is True
            yield types.SimpleNamespace(
                method="thread/tokenUsage/updated",
                payload={"token_usage": {"input_tokens": 120, "output_tokens": 25}},
            )
            yield make_mcp_completed_event("x = 42")
            yield types.SimpleNamespace(
                method="turn/completed", payload={"turn": {"status": "interrupted"}}
            )

    recorded = install_fake_codex(monkeypatch, lambda *a: _Turn())
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        res = asyncio.run(backend.submit_turn(request=_sample_request(), tools=gate))
        asyncio.run(backend.aclose())
    finally:
        tools.close()

    assert res.status == "completed" and res.code == "x = 42"
    assert res.input_tokens == 120 and res.output_tokens == 25
    assert interrupted is True
    assert len(recorded["closes"]) == 1


def test_codex_text_backend_errors_overflow_timeout_and_cancel(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home"))
    tools = make_policy_tools(unsandboxed_worker / "codex_err")
    try:
        # 1. Context-window failure from turn/completed -> token_window_exceeded.
        class _OverflowTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                yield types.SimpleNamespace(
                    method="turn/completed",
                    payload={
                        "turn": {
                            "status": "failed",
                            "error": {"message": "context_length_exceeded"},
                        }
                    },
                )

        install_fake_codex(monkeypatch, lambda *a: _OverflowTurn())
        b1 = CodexTextBackend(cwd=unsandboxed_worker / "cwd1")
        g1 = _ToolGate(tools)
        g1.begin_turn(turn=1, next_cell_index=1)
        r1 = asyncio.run(b1.submit_turn(request=_sample_request(), tools=g1))
        asyncio.run(b1.aclose())
        assert r1.status == "token_window_exceeded"

        # 2. Stream ends without turn/completed -> retryable error.
        class _EofTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                if False:
                    yield None

        install_fake_codex(monkeypatch, lambda *a: _EofTurn())
        b2 = CodexTextBackend(cwd=unsandboxed_worker / "cwd2")
        g2 = _ToolGate(tools)
        g2.begin_turn(turn=1, next_cell_index=1)
        r2 = asyncio.run(b2.submit_turn(request=_sample_request(), tools=g2))
        asyncio.run(b2.aclose())
        assert r2.status == "error" and r2.retryable is True

        # 3. Timeout triggers retryable timeout error; pre-cancelled returns cancelled.
        class _HangTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                await asyncio.sleep(5.0)
                yield None

        install_fake_codex(monkeypatch, lambda *a: _HangTurn())
        b3 = CodexTextBackend(cwd=unsandboxed_worker / "cwd3")
        g3 = _ToolGate(tools)
        g3.begin_turn(turn=1, next_cell_index=1)
        r3 = asyncio.run(
            b3.submit_turn(request=_sample_request(), tools=g3, timeout_s=0.05)
        )
        assert r3.status == "error" and r3.retryable is True
        b3.cancel()
        r3_c = asyncio.run(b3.submit_turn(request=_sample_request(), tools=g3))
        assert r3_c.status == "cancelled"
        asyncio.run(b3.aclose())
    finally:
        tools.close()
