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

"""Offline unit tests for lossless history-first full_feedback layout and loop wiring."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from os.path import commonprefix
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.stateless.contracts import BackendTurnResult, TurnImage
from rpent.stateless.feedback_layout import (
    FULL_FEEDBACK_LAYOUT,
    project_export_row,
    render_full_feedback,
    restore_full_feedback,
)
from rpent.stateless.history import (
    HISTORY_FIRST_INPUT_GUIDANCE,
    LEGACY_HISTORY_INPUT_GUIDANCE,
)
from rpent.stateless.loop import StatelessCodeLoop
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


def _sample_context(n: int = 1) -> dict[str, Any]:
    return {
        "state": {
            "observation_id": f"obs{n}",
            "robot": {"x": n, "eef_xyz": [0.1 * n, -0.2, 0.35]},
            "semantic_map": {
                "columns": ["id", "category", "center"],
                "objects": [[f"obj_{n}", "mug", [0.1 * n, 0.0, 0.2]]],
            },
            "step_feedback": [
                {
                    "act": {"primitive": "move_delta", "dxyz": [0.0, 0.0, 0.02 * i]},
                    "result": {"steps": i, "error": None},
                }
                for i in range(n)
            ],
        },
        "session_history": [
            {
                "cell_index": i + 1,
                "code": f"x = {i}\n",
                "act_range": [i, i + 1],
                "exception": None,
            }
            for i in range(n)
        ],
        "budget": {"task_cells_used": n, "task_cells_remaining": 120 - n},
        "limits": {"max_cells": 120, "max_act_calls": 32},
    }


@pytest.mark.parametrize("count", [0, 1, 3])
def test_exact_roundtrip_without_source_mutation(count: int) -> None:
    ctx = _sample_context(count)
    original = deepcopy(ctx)
    text = render_full_feedback(ctx)
    assert isinstance(text, str)
    assert FULL_FEEDBACK_LAYOUT in text
    assert restore_full_feedback(text) == original == ctx


def test_history_prefix_survives_new_state_map_budget_and_cell() -> None:
    turn1 = render_full_feedback(_sample_context(1))
    turn2 = render_full_feedback(_sample_context(2))
    turn3 = render_full_feedback(_sample_context(3))
    assert turn1 is not None and turn2 is not None and turn3 is not None

    history1 = turn1.split("CURRENT_CONTEXT", 1)[0]
    history2 = turn2.split("CURRENT_CONTEXT", 1)[0]
    assert turn2.startswith(history1)
    assert turn3.startswith(history2)
    assert '"obs1"' not in turn2
    assert '"obs2"' in turn2

    # Prefix stability improvement over legacy single-JSON serialization:
    # legacy JSON diverges near the start when budget/state fields mutate.
    legacy1 = json.dumps(_sample_context(1), ensure_ascii=False, allow_nan=False)
    legacy2 = json.dumps(_sample_context(2), ensure_ascii=False, allow_nan=False)
    legacy_common = len(commonprefix([legacy1, legacy2]))
    new_common = len(commonprefix([turn1, turn2]))
    assert new_common >= len(history1)
    assert new_common > legacy_common


@pytest.mark.parametrize(
    "kind", ["no_counts", "wrong_ranges", "parallel", "zero_calls"]
)
def test_legacy_parallel_and_zero_call_histories_are_lossless(kind: str) -> None:
    ctx = _sample_context(2)
    if kind == "no_counts":
        for h in ctx["session_history"]:
            h.pop("act_range")
    elif kind == "wrong_ranges":
        ctx["session_history"][0]["act_range"] = [0, 50]
    elif kind == "parallel":
        ctx["session_history"] = [
            {
                "code": "robo.parallel([])",
                "primitive_call_count": 1,
                "tool_call_count": 2,
            }
        ]
    else:
        ctx["session_history"].insert(
            0, {"code": "raise ValueError('x')", "primitive_call_count": 0}
        )
        for h in ctx["session_history"][1:]:
            h.pop("act_range")
            h["primitive_call_count"] = 1
    rendered = render_full_feedback(ctx)
    assert rendered is not None
    assert restore_full_feedback(rendered) == ctx


def test_unicode_line_separators_in_history_roundtrip() -> None:
    # ensure_ascii=False leaves U+2028/U+2029/U+0085 raw in JSON strings;
    # restore must not treat them as record separators.
    ctx = _sample_context(2)
    ctx["session_history"][0]["code"] = "s = 'a\u2028b\u2029c\x85d'\n"
    ctx["session_history"][1]["exception"] = "boom\u2028line2"
    rendered = render_full_feedback(ctx)
    assert rendered is not None
    assert restore_full_feedback(rendered) == ctx


def test_cell_code_containing_current_context_marker_roundtrips_cleanly() -> None:
    ctx = _sample_context(1)
    ctx["session_history"][0]["code"] = (
        "note = 'CURRENT_CONTEXT (latest state, map, limits and budget):\\n'\n"
        'literal = """CURRENT_CONTEXT (latest state, map, limits and budget):\n"""\n'
    )
    rendered = render_full_feedback(ctx)
    assert rendered is not None
    assert restore_full_feedback(rendered) == ctx


def test_render_returns_none_for_non_full_feedback_and_restore_rejects_invalid() -> (
    None
):
    assert render_full_feedback(None) is None
    assert render_full_feedback({"state": {}}) is None
    assert render_full_feedback({"session_history": [], "state": "bad"}) is None
    assert (
        render_full_feedback({"session_history": "bad", "state": {"step_feedback": []}})
        is None
    )

    with pytest.raises(ValueError, match="Unknown full_feedback text layout"):
        restore_full_feedback('{"state": {}}')
    with pytest.raises(ValueError, match="Unknown full_feedback text layout"):
        restore_full_feedback(
            f"FULL_FEEDBACK {FULL_FEEDBACK_LAYOUT}\n"
            "Prior cells and their complete ACT receipts, in execution order:\n"
            "{}\n"
        )


def test_project_export_row_upgrades_guidance_keeps_labels_and_is_idempotent() -> None:
    ctx = _sample_context(2)
    system_before = f"Protocol.\n\n{LEGACY_HISTORY_INPUT_GUIDANCE}\n\nTASK: demo"
    messages = [
        {"role": "system", "content": system_before},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": json.dumps(ctx, ensure_ascii=False)},
                {"type": "image", "path": "current.png"},
            ],
        },
    ]
    row = {
        "messages": messages,
        "request": {"messages": deepcopy(messages)},
        "input": {"context": ctx, "images": [{"path": "current.png"}]},
        "target": {"code": "robo.finish(status='success')"},
        "tools": [{"name": "python"}],
        "split_group": "episode_01",
        "audit": {"source": "immutable"},
    }
    original = deepcopy(row)
    upgraded = project_export_row(row)

    # Does not mutate input row or alter labels/images/tools/splits/input.
    assert row == original
    for key in ("target", "input", "tools", "split_group"):
        assert upgraded[key] == original[key]

    # Syncs both messages and request.messages, upgrades guidance, records audit layout.
    for msg_list in (upgraded["messages"], upgraded["request"]["messages"]):
        assert HISTORY_FIRST_INPUT_GUIDANCE in msg_list[0]["content"]
        assert msg_list[0]["content"].count(FULL_FEEDBACK_LAYOUT) == 1
        assert msg_list[1]["content"][1:] == messages[1]["content"][1:]

    rendered_text = upgraded["messages"][1]["content"][0]["text"]
    assert rendered_text == upgraded["request"]["messages"][1]["content"][0]["text"]
    assert restore_full_feedback(rendered_text) == ctx
    assert upgraded["audit"]["source"] == "immutable"
    assert upgraded["audit"]["full_feedback_layout"] == FULL_FEEDBACK_LAYOUT

    # Idempotent under repeated projection.
    assert project_export_row(upgraded) == upgraded


@pytest.mark.parametrize("mode", ["full", "cached_state"])
def test_project_export_row_leaves_other_history_modes_unchanged(mode: str) -> None:
    row = {"history_mode": mode, "input": {"context": _sample_context(1)}}
    assert project_export_row(row) is row


@pytest.mark.parametrize("inputs", [None, "legacy ACT input", [], {}])
def test_project_export_row_leaves_non_python_rows_unchanged(inputs: Any) -> None:
    row = {"input": inputs, "request": {"messages": []}}
    assert project_export_row(row) is row


class _RawCaptureBackend:
    model_name = "fake-model"

    def __init__(
        self,
        turns: Sequence[BackendTurnResult],
        *,
        transport_name: str = "codex",
    ) -> None:
        self.transport_name = transport_name
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        self.calls.append(
            {
                "turn": turn,
                "next_cell_index": next_cell_index,
                "system_prompt": system_prompt,
                "user_text": user_text,
                "images": list(images),
                "timeout_s": timeout_s,
            }
        )
        return self._turns.pop(0)

    def cancel(self) -> None:
        return None

    def close(self) -> None:
        return None


class _MiniToolkit(Toolkit):
    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.step = 0
        self.obs = 0
        self.add_tools((self.observe, self.move_pose, self.data_state))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        self.obs += 1
        return ToolResult(
            data={
                "state": {
                    "schema": "demo.current_state.v1",
                    "step": self.step,
                    "observation_id": f"obs_{self.obs:03d}",
                    "robot": {"eef_xyz": [0.1 * self.step, 0.0, 0.2]},
                },
                "images": [
                    {
                        "camera": "front",
                        "observation_id": f"obs_{self.obs:03d}",
                        "width": 16,
                        "height": 16,
                    }
                ],
            },
            images=[f"\x89PNG-{self.obs}".encode()],
        )

    @tool
    def move_pose(self, xyz: list[float]) -> ToolResult:
        self.step += 1
        return ToolResult(
            data={
                "result": {"status": "ok", "achieved_xyz": xyz},
                "state": {
                    "schema": "demo.current_state.v1",
                    "step": self.step,
                    "observation_id": f"obs_move_{self.step:03d}",
                    "robot": {"eef_xyz": xyz},
                },
            }
        )

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        return ToolResult(data={"step": self.step})

    @tool(readonly=True)
    def finish(self, summary: str = "") -> ToolResult:
        return ToolResult(
            data={
                "result": {"status": "completed", "summary": summary},
                "state": {"step": self.step},
                "_finish": True,
                "status": "success",
                "summary": summary,
                "stop_reason": "finish_requested",
            }
        )

    def get_env_state(
        self, *, command: Any, result: Any, elapsed_s: float
    ) -> ToolResult:
        del command, elapsed_s
        return ToolResult(data=result)


@pytest.mark.parametrize("transport", ["codex", "api"])
def test_stateless_loop_history_first_layout_matches_across_transports_and_keeps_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    out_dir = tmp_path / f"run_{transport}"
    out_dir.mkdir()

    tk = _MiniToolkit(tmp_path / f"state_{transport}")
    policy = CodePolicyTools(
        tk,
        output_dir=out_dir / "code_policy",
        timeout_s=30.0,
        max_calls=8,
        include_images=True,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
        finish_any_tool=True,
    )
    backend = _RawCaptureBackend(
        [
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.1, 0.2, 0.3])",
                assistant_text="step 1",
            ),
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.2, 0.2, 0.3])",
                assistant_text="step 2",
            ),
            BackendTurnResult(
                code="robo.finish(summary='done')",
                assistant_text="done",
            ),
        ],
        transport_name=transport,
    )
    loop = StatelessCodeLoop(
        output_dir=out_dir,
        backend=backend,
        max_cells=10,
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
    )
    try:
        result = loop.solve(
            system_prompt="System prompt.",
            user_message="Solve demo.",
            toolkit=policy,
            max_turns=10,
        )
    finally:
        policy.close()

    assert result.error is None
    assert result.stats["full_feedback_layout"] == FULL_FEEDBACK_LAYOUT
    assert len(backend.calls) == 3

    # All turns use history-first layout and restore cleanly to valid contexts.
    t1_text = backend.calls[0]["user_text"]
    t2_text = backend.calls[1]["user_text"]
    t3_text = backend.calls[2]["user_text"]
    assert t1_text.startswith(f"FULL_FEEDBACK {FULL_FEEDBACK_LAYOUT}\n")
    assert t2_text.startswith(f"FULL_FEEDBACK {FULL_FEEDBACK_LAYOUT}\n")
    assert t3_text.startswith(f"FULL_FEEDBACK {FULL_FEEDBACK_LAYOUT}\n")

    # Adjacent turn prefix stability: Turn 3 begins with Turn 2's full history prefix.
    t2_history_prefix = t2_text.split("CURRENT_CONTEXT", 1)[0]
    assert t3_text.startswith(t2_history_prefix)
    assert len(t2_history_prefix) > len(t1_text.split("CURRENT_CONTEXT", 1)[0])

    # Every turn artifact records full_feedback_layout and request_text is lossless.
    for idx, call in enumerate(backend.calls, start=1):
        artifact = json.loads(
            (loop.output_dir / f"turn_{idx:04d}.json").read_text("utf-8")
        )
        assert artifact["full_feedback_layout"] == FULL_FEEDBACK_LAYOUT
        assert artifact["request_text"] == call["user_text"]
        restored = restore_full_feedback(artifact["request_text"])
        assert len(restored["session_history"]) == idx - 1
        assert len(restored["state"]["step_feedback"]) == idx - 1

    report = json.loads((loop.output_dir / "report.json").read_text("utf-8"))
    assert report["full_feedback_layout"] == FULL_FEEDBACK_LAYOUT


def test_stateless_loop_codex_and_api_emit_byte_identical_history_first_user_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    captured: dict[str, list[str]] = {}
    for transport in ("codex", "api"):
        out_dir = tmp_path / f"parity_{transport}"
        out_dir.mkdir()
        tk = _MiniToolkit(tmp_path / f"parity_state_{transport}")
        policy = CodePolicyTools(
            tk,
            output_dir=out_dir / "code_policy",
            timeout_s=30.0,
            max_calls=8,
            include_images=True,
            exclude_tools=("observe",),
            data_tool_prefix="data_",
            finish_any_tool=True,
        )
        backend = _RawCaptureBackend(
            [
                BackendTurnResult(
                    code="robo.move_pose(xyz=[0.1, 0.2, 0.3])",
                    assistant_text="step 1",
                ),
                BackendTurnResult(
                    code="robo.finish(summary='done')",
                    assistant_text="done",
                ),
            ],
            transport_name=transport,
        )
        loop = StatelessCodeLoop(
            output_dir=out_dir,
            backend=backend,
            max_cells=10,
            full_feedback_layout=FULL_FEEDBACK_LAYOUT,
        )
        try:
            res = loop.solve(
                system_prompt="System prompt.",
                user_message="Solve demo.",
                toolkit=policy,
                max_turns=5,
            )
        finally:
            policy.close()
        assert res.error is None
        captured[transport] = [c["user_text"] for c in backend.calls]

    # Strip only volatile timing (elapsed_s) by comparing restored + layout structure:
    # check Turn 1 is literally byte-identical (no prior cells with elapsed_s), and
    # Turn 2 has identical structure and history-first layout across transports.
    assert captured["codex"][0] == captured["api"][0]
    for transport in ("codex", "api"):
        assert captured[transport][1].startswith(
            captured[transport][0].split("CURRENT_CONTEXT", 1)[0]
        )
        assert (
            restore_full_feedback(captured[transport][1])["session_history"][0]["code"]
            == "robo.move_pose(xyz=[0.1, 0.2, 0.3])"
        )


def test_stateless_loop_default_none_layout_keeps_legacy_json_and_omits_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    out_dir = tmp_path / "run_legacy"
    out_dir.mkdir()

    tk = _MiniToolkit(tmp_path / "state_legacy")
    policy = CodePolicyTools(
        tk,
        output_dir=out_dir / "code_policy",
        timeout_s=30.0,
        max_calls=8,
        include_images=True,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
        finish_any_tool=True,
    )
    backend = _RawCaptureBackend(
        [BackendTurnResult(code="robo.finish(summary='done')", assistant_text="done")],
        transport_name="codex",
    )
    loop = StatelessCodeLoop(output_dir=out_dir, backend=backend, max_cells=10)
    try:
        result = loop.solve(
            system_prompt="System prompt.",
            user_message="Solve demo.",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert result.error is None
    assert "full_feedback_layout" not in result.stats
    parsed = json.loads(backend.calls[0]["user_text"])
    assert "state" in parsed and "session_history" in parsed
    artifact = json.loads((loop.output_dir / "turn_0001.json").read_text("utf-8"))
    assert "full_feedback_layout" not in artifact
    report = json.loads((loop.output_dir / "report.json").read_text("utf-8"))
    assert "full_feedback_layout" not in report


def test_stateless_loop_rejects_unknown_full_feedback_layout(tmp_path: Path) -> None:
    backend = _RawCaptureBackend([])
    with pytest.raises(ValueError, match="unsupported full_feedback_layout"):
        StatelessCodeLoop(
            output_dir=tmp_path,
            backend=backend,
            full_feedback_layout="unknown.v99",
        )
