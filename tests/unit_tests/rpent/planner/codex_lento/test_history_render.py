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

"""Unit tests for ``codex_lento`` history rendering and prompt adaptation."""

from __future__ import annotations

import base64
import json

import numpy as np
import pytest

from rpent.planner.codex_lento.history import (
    BUDGET_SCOPE_NOTE,
    DEFAULT_PROTECTED_SECTION_RE,
    RECONSTRUCTED_HISTORY_FORMAT_PROMPT,
    CellRecord,
    ExecutionLimits,
    HistoryStore,
    InputTokenBudgetExceeded,
    ObservationImage,
    ObservationSnapshot,
    _project_call_result,
    adapt_system_prompt,
    render_codex_turn_input,
)
from rpent.planner.codex_lento.observation import extract_observation
from rpent.planner.codex_lento.planner import CodexLentoPlanner
from rpent.planner.utils.http_mcp_server import mcp_result
from rpent.prompt.stateless_code import (
    CODEX_ASYNC_TOOL_PROTOCOL,
    PROTECTED_SECTION_RE,
)
from rpent.tools import ToolResult

from .conftest import ScriptedRuntime

_PNG = b"\x89PNG\r\n\x1a\nfake"


def _default_limits() -> ExecutionLimits:
    return ExecutionLimits(
        max_turns=10,
        code_timeout_s=60.0,
        code_max_calls=8,
        wall_timeout_s=300.0,
    )


def test_adapt_system_prompt_inserts_before_protected_section_idempotently() -> None:
    raw = "Header rules.\n\nRobot operating knowledge:\nKeep below.\n"
    adapted = adapt_system_prompt(raw)
    assert adapted.index(RECONSTRUCTED_HISTORY_FORMAT_PROMPT) < adapted.index(
        "Robot operating knowledge:"
    )
    assert adapt_system_prompt(adapted) == adapted
    assert adapt_system_prompt("   ") == "   "


def test_adapt_system_prompt_without_protected_section_re_appends() -> None:
    raw = "Header rules.\n\nRobot operating knowledge:\nKeep below.\n"
    adapted = adapt_system_prompt(raw, protected_section_re=None)
    assert adapted.index("Robot operating knowledge:") < adapted.index(
        RECONSTRUCTED_HISTORY_FORMAT_PROMPT
    )
    assert adapt_system_prompt(adapted, protected_section_re=None) == adapted


def test_default_protected_section_re_matches_prompt_module() -> None:
    assert DEFAULT_PROTECTED_SECTION_RE.pattern == PROTECTED_SECTION_RE.pattern
    boxed = "Header rules.\n\n═══\nRobot operating knowledge\nKeep below.\n"
    adapted = adapt_system_prompt(boxed)
    assert adapted.index(RECONSTRUCTED_HISTORY_FORMAT_PROMPT) < adapted.index(
        "═══\nRobot operating knowledge"
    )


def test_codex_lento_effective_system_prompt_adapts_tool_names_and_protocol() -> None:
    planner = CodexLentoPlanner(runtime=ScriptedRuntime([]))
    raw = (
        "Submit one `python` call using python(code=...).\n\n"
        "Robot operating knowledge:\n"
        "Keep `python` untouched here.\n"
    )
    effective = planner.effective_system_prompt(raw)
    assert RECONSTRUCTED_HISTORY_FORMAT_PROMPT in effective
    assert CODEX_ASYNC_TOOL_PROTOCOL in effective
    head, tail = effective.split("Robot operating knowledge:", 1)
    assert "`tools.mcp__rpent__python`" in head
    assert "tools.mcp__rpent__python(code=...)" in head
    assert "Keep `python` untouched here." in tail
    assert planner.effective_system_prompt("") == ""


def test_project_call_result_strips_bulky_fields_and_merges_errors() -> None:
    projected = _project_call_result(
        {
            "tool": "move",
            "arguments": {"x": 1.0, "primitive": "ignored"},
            "result": {
                "result": {"ok": True, "images": [b"huge"], "arr": np.zeros((10, 10))},
                "state": {"step": 1},
            },
            "error": "minor warning",
        }
    )
    assert projected["act"] == {"primitive": "move", "x": 1.0}
    assert projected["result"]["ok"] is True
    assert "images" not in projected["result"]
    assert projected["result"]["arr"].startswith("<ndarray shape=(10, 10)")
    assert projected["result"]["error"] == "minor warning"


def test_render_codex_turn_input_renders_history_context_images_and_no_images() -> None:
    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=1,
            code="robo.move(dx=0.1)",
            calls=({"tool": "move", "arguments": {"dx": 0.1}, "result": {"ok": True}},),
            elapsed_s=1.25,
            stop_reason="completed",
            assistant_note="moving closer",
        )
    )
    store.append_note(2, "checking grasp")
    obs = ObservationSnapshot(
        state={"gripper": "open", "step": 2},
        images=(
            ObservationImage(data=_PNG, label="front"),
            ObservationImage(data=b"", label="empty_ignored"),
        ),
        step_index=2,
    )

    entries = render_codex_turn_input(
        turn=3,
        task_prompt="Pick up the red cube.",
        history=store,
        observation=obs,
        limits=_default_limits(),
        memo={"count": 2},
        extra_instruction="Call tools.mcp__rpent__python(code=...).",
        no_images=False,
        system_prompt="System rules.",
        max_input_tokens=100_000,
    )
    assert len(entries) == 2
    assert entries[0]["type"] == "text"
    assert entries[1]["type"] == "image"
    assert entries[1]["url"] == (
        "data:image/png;base64," + base64.b64encode(_PNG).decode("ascii")
    )

    body = entries[0]["text"]
    prefix, after_current = body.split(
        "CURRENT_CONTEXT (latest state, limits and budget):\n", 1
    )
    assert "Pick up the red cube." in prefix
    assert body.endswith("\n[front]\n")

    # History JSONL lines appear in execution order.
    jsonl_lines = [line for line in prefix.splitlines() if line.startswith("{")]
    assert len(jsonl_lines) == 2
    cell_ev = json.loads(jsonl_lines[0])
    assert cell_ev["cell"]["cell_id"] == "cell_000001"
    assert cell_ev["cell"]["act_range"] == [0, 1]
    assert cell_ev["cell"]["assistant_note"] == "moving closer"
    assert cell_ev["act_feedback"][0]["act"] == {"primitive": "move", "dx": 0.1}
    assert json.loads(jsonl_lines[1]) == {
        "assistant_note": {"turn": 2, "text": "checking grasp"}
    }

    # CURRENT_CONTEXT JSON and INSTRUCTION appear in the dynamic tail.
    current_json_str, instruction_tail = after_current.split("\n\nINSTRUCTION:\n", 1)
    assert instruction_tail.startswith("Call tools.mcp__rpent__python(code=...).")
    current = json.loads(current_json_str)
    assert current["turn"] == 3
    assert current["memo"] == {"count": 2}
    assert current["step_index"] == 2
    assert current["attached_images"] == ["front"]
    assert current["observation"] == {"gripper": "open", "step": 2}
    assert current["budget"]["task_cells_limit"] == 10
    assert current["budget"]["task_cells_executed"] == 1
    assert current["budget"]["task_cells_remaining"] == 9
    assert current["budget"]["scope"] == BUDGET_SCOPE_NOTE

    # no_images=True omits image entries and image labels.
    no_img = render_codex_turn_input(
        turn=3,
        task_prompt="Pick up the red cube.",
        history=store,
        observation=obs,
        limits=_default_limits(),
        memo={"count": 2},
        no_images=True,
        system_prompt="System rules.",
        max_input_tokens=100_000,
    )
    assert len(no_img) == 1
    assert no_img[0]["type"] == "text"
    assert "[front]" not in no_img[0]["text"]


def test_render_codex_turn_input_token_budget_exceeded() -> None:
    with pytest.raises(InputTokenBudgetExceeded) as exc_info:
        render_codex_turn_input(
            turn=1,
            task_prompt="Pick up the red cube.",
            history=HistoryStore(),
            observation=None,
            limits=_default_limits(),
            memo={},
            system_prompt="System rules. " * 20,
            max_input_tokens=10,
        )
    assert exc_info.value.limit == 10
    assert exc_info.value.estimated_tokens > 10


def test_reordered_camera_blocks_keep_their_labels_and_media_types() -> None:
    original = ToolResult(
        data={"step": 3, "images": ["front", "left", "right"]},
        images=[_PNG, b"left", b"\xff\xd8\xffright"],
    )
    front, _, right = original.iter_images()
    result = ToolResult.from_images(original.data, [right, front])
    state, parts, step = extract_observation(result, no_images=False)
    snapshot = ObservationSnapshot(state=state, images=tuple(parts), step_index=step)

    entries = render_codex_turn_input(
        turn=1,
        task_prompt="Pick up the red cube.",
        history=HistoryStore(),
        observation=snapshot,
        limits=_default_limits(),
        memo={},
        no_images=False,
        max_input_tokens=100_000,
    )
    # Entries layout: [text + right_label, right_img, front_label, front_img]
    assert len(entries) == 4
    blocks = mcp_result(result)["content"]
    for entry_idx, block_idx, (raw, meta) in zip(
        (0, 2), (-4, -2), (right, front), strict=True
    ):
        assert meta.label in entries[entry_idx]["text"]
        assert entries[entry_idx + 1]["type"] == "image"
        assert entries[entry_idx + 1]["url"] == (
            f"data:{meta.media_type};base64," + base64.b64encode(raw).decode("ascii")
        )
        assert blocks[block_idx]["text"] == meta.label
        assert blocks[block_idx + 1]["mimeType"] == meta.media_type
