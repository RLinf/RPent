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

"""Unit tests for ``ReconstructedHistoryStrategy``."""

from __future__ import annotations

import json

import numpy as np

from rpent.planner.context.reconstructed_history import (
    BUDGET_SCOPE_NOTE,
    RECONSTRUCTED_HISTORY_FORMAT_PROMPT,
    ReconstructedHistoryStrategy,
    _project_call_result,
)
from rpent.planner.context.strategy import (
    ExecutionLimits,
    TokenBudget,
    TurnContext,
    validate_request,
)
from rpent.planner.context.types import (
    CellRecord,
    HistoryStore,
    ImagePart,
    ObservationSnapshot,
    TextPart,
)

_PNG = b"\x89PNG\r\n\x1a\nfake"


def _make_ctx(
    *,
    events: HistoryStore | None = None,
    observation: ObservationSnapshot | None = None,
    turn: int = 1,
    memo: dict[str, object] | None = None,
    extra_instruction: str | None = None,
) -> TurnContext:
    return TurnContext(
        turn=turn,
        task_prompt="Pick up the red cube.",
        system_prompt="System rules.",
        events=events if events is not None else HistoryStore(),
        observation=observation,
        memo=memo or {},
        limits=ExecutionLimits(
            max_turns=10,
            code_timeout_s=60.0,
            code_max_calls=8,
            wall_timeout_s=300.0,
        ),
        budget=TokenBudget(window=100_000),
        extra_instruction=extra_instruction,
    )


def test_adapt_system_prompt_inserts_before_protected_section_idempotently() -> None:
    from rpent.prompt.stateless_code import PROTECTED_SECTION_RE

    strategy = ReconstructedHistoryStrategy(protected_section_re=PROTECTED_SECTION_RE)
    raw = "Header rules.\n\nRobot operating knowledge:\nKeep below.\n"
    adapted = strategy.adapt_system_prompt(raw)
    assert adapted.index(RECONSTRUCTED_HISTORY_FORMAT_PROMPT) < adapted.index(
        "Robot operating knowledge:"
    )
    assert strategy.adapt_system_prompt(adapted) == adapted
    assert strategy.adapt_system_prompt("   ") == "   "


def test_adapt_system_prompt_without_protected_section_re_appends() -> None:
    strategy = ReconstructedHistoryStrategy(protected_section_re=None)
    raw = "Header rules.\n\nRobot operating knowledge:\nKeep below.\n"
    adapted = strategy.adapt_system_prompt(raw)
    assert adapted.index("Robot operating knowledge:") < adapted.index(
        RECONSTRUCTED_HISTORY_FORMAT_PROMPT
    )
    assert strategy.adapt_system_prompt(adapted) == adapted


def test_default_protected_section_re_matches_prompt_module() -> None:
    from rpent.planner.context.reconstructed_history import (
        DEFAULT_PROTECTED_SECTION_RE,
    )
    from rpent.planner.context.strategy import load_strategy
    from rpent.prompt.stateless_code import PROTECTED_SECTION_RE

    assert DEFAULT_PROTECTED_SECTION_RE.pattern == PROTECTED_SECTION_RE.pattern
    assert DEFAULT_PROTECTED_SECTION_RE.flags == PROTECTED_SECTION_RE.flags

    raw = "Header rules.\n\nRobot operating knowledge:\nKeep below.\n"
    for strategy in (
        ReconstructedHistoryStrategy(),
        load_strategy("reconstructed_history"),
    ):
        assert strategy is not None
        adapted = strategy.adapt_system_prompt(raw)
        assert adapted.index(RECONSTRUCTED_HISTORY_FORMAT_PROMPT) < adapted.index(
            "Robot operating knowledge:"
        )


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


def test_build_request_renders_cache_split_history_context_and_images() -> None:
    strategy = ReconstructedHistoryStrategy()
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
            ImagePart(data=_PNG, label="front"),
            ImagePart(data=b"", label="empty_ignored"),
        ),
        step_index=2,
    )
    ctx = _make_ctx(
        events=store,
        observation=obs,
        turn=3,
        memo={"count": 2},
        extra_instruction="Call python(code=...).",
    )

    req = strategy.build_request(ctx)
    assert validate_request(req) > 0
    assert req.system == "System rules."
    assert len(req.items) == 1
    parts = req.items[0].parts
    assert isinstance(parts[0], TextPart) and parts[0].cache_boundary is True
    assert isinstance(parts[1], TextPart) and parts[1].cache_boundary is False
    assert (
        len(parts) == 3
        and isinstance(parts[2], ImagePart)
        and parts[2].label == "front"
    )

    # Static prefix holds TASK + JSONL history lines in order.
    prefix_lines = parts[0].text.splitlines()
    assert "Pick up the red cube." in parts[0].text
    jsonl_lines = [line for line in prefix_lines if line.startswith("{")]
    assert len(jsonl_lines) == 2
    cell_ev = json.loads(jsonl_lines[0])
    assert cell_ev["cell"]["cell_id"] == "cell_000001"
    assert cell_ev["cell"]["act_range"] == [0, 1]
    assert cell_ev["cell"]["assistant_note"] == "moving closer"
    assert cell_ev["act_feedback"][0]["act"] == {"primitive": "move", "dx": 0.1}
    assert json.loads(jsonl_lines[1]) == {
        "assistant_note": {"turn": 2, "text": "checking grasp"}
    }

    # Dynamic suffix holds CURRENT_CONTEXT JSON and INSTRUCTION.
    current_json_str, instruction_part = parts[1].text.split("\n\nINSTRUCTION:\n", 1)
    assert instruction_part == "Call python(code=...)."
    current = json.loads(current_json_str.split("\n", 1)[1])
    assert current["turn"] == 3
    assert current["memo"] == {"count": 2}
    assert current["step_index"] == 2
    assert current["attached_images"] == ["front"]
    assert current["observation"] == {"gripper": "open", "step": 2}
    assert current["budget"]["task_cells_limit"] == 10
    assert current["budget"]["task_cells_executed"] == 1
    assert current["budget"]["task_cells_remaining"] == 9
    assert current["budget"]["scope"] == BUDGET_SCOPE_NOTE


def test_reordered_camera_blocks_keep_their_labels_and_media_types():
    from rpent.planner.context.adapters import (
        request_to_openai_messages,
        request_to_pydantic_ai,
    )
    from rpent.planner.stateless.observation import extract_observation
    from rpent.planner.utils.http_mcp_server import mcp_result
    from rpent.tools import ToolResult

    original = ToolResult(
        data={"step": 3, "images": ["front", "left", "right"]},
        images=[_PNG, b"left", b"\xff\xd8\xffright"],
    )
    front, _, right = original.iter_images()
    result = ToolResult.from_images(original.data, [right, front])
    state, parts, step = extract_observation(result, no_images=False)
    snapshot = ObservationSnapshot(state=state, images=tuple(parts), step_index=step)
    request = ReconstructedHistoryStrategy().build_request(
        _make_ctx(observation=snapshot)
    )
    assert request.items[0].parts[-2:] == snapshot.images
    prompt, _ = request_to_pydantic_ai(request)
    content = request_to_openai_messages(request)[-1]["content"]
    blocks = mcp_result(result)["content"]
    for i, (raw, meta) in zip((-4, -2), (right, front), strict=True):
        assert meta.label in prompt[i] and prompt[i + 1].data == raw
        assert meta.label in content[i]["text"]
        assert content[i + 1]["image_url"]["url"].startswith(f"data:{meta.media_type};")
        assert blocks[i]["text"] == meta.label
        assert blocks[i + 1]["mimeType"] == meta.media_type
