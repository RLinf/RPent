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

from rpent.planner.context.history import (
    ConversationHistory,
    _opening_item,
    _retry_item,
    _tool_return_item,
)
from rpent.planner.context.reconstructed_history import (
    BUDGET_SCOPE_NOTE,
    RECONSTRUCTED_HISTORY_FORMAT_PROMPT,
    ReconstructedHistoryStrategy,
    _latest_turn_images,
    _project_call_result,
)
from rpent.planner.context.strategy import (
    ExecutionLimits,
    TokenBudget,
    TurnContext,
    validate_request,
)
from rpent.planner.context.types import (
    ImagePart,
    Item,
    ObservationSnapshot,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)

_PNG = b"\x89PNG\r\n\x1a\nfake"


def _make_ctx(
    *,
    items: tuple[Item, ...] = (),
    observation: ObservationSnapshot | None = None,
    turn: int = 1,
    memo: dict[str, object] | None = None,
    extra_instruction: str | None = None,
    limits: ExecutionLimits | None = ExecutionLimits(
        max_turns=10,
        code_timeout_s=60.0,
        code_max_calls=8,
        wall_timeout_s=300.0,
    ),
) -> TurnContext:
    return TurnContext(
        turn=turn,
        task_prompt="Pick up the red cube.",
        system_prompt="System rules.",
        items=items,
        observation=observation,
        memo=memo or {},
        limits=limits,
        budget=TokenBudget(window=100_000),
        extra_instruction=extra_instruction,
    )


def test_adapt_system_prompt_inserts_before_protected_section_idempotently() -> None:
    strategy = ReconstructedHistoryStrategy()
    raw = "Header rules.\n\nRobot operating knowledge:\nKeep below.\n"
    adapted = strategy.adapt_system_prompt(raw)
    assert adapted.index(RECONSTRUCTED_HISTORY_FORMAT_PROMPT) < adapted.index(
        "Robot operating knowledge:"
    )
    assert strategy.adapt_system_prompt(adapted) == adapted
    assert strategy.adapt_system_prompt("   ") == "   "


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
    history = ConversationHistory(system_prompt="System rules.")
    history.append_cell(
        cell_id=1,
        turn=1,
        code="robo.move(dx=0.1)",
        calls=({"tool": "move", "arguments": {"dx": 0.1}, "result": {"ok": True}},),
        elapsed_s=1.25,
        stop_reason="completed",
        assistant_note="moving closer",
    )
    history.append_note(2, "checking grasp")
    obs = ObservationSnapshot(
        state={"gripper": "open", "step": 2},
        images=(
            ImagePart(data=_PNG, label="front"),
            ImagePart(data=b"", label="empty_ignored"),
        ),
        step_index=2,
    )
    ctx = _make_ctx(
        items=tuple(history.items),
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


def test_build_request_renders_generic_non_python_tool_items_without_limits() -> None:
    strategy = ReconstructedHistoryStrategy()
    items = (
        Item(role="user", parts=(TextPart("Inspect the scene."),), turn=1),
        Item(
            role="assistant",
            parts=(
                TextPart("Reading sensor first."),
                ToolCallPart(call_id="t1", name="read_sensor", arguments={"key": "a"}),
            ),
            turn=1,
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(
                    call_id="t1",
                    name="read_sensor",
                    content={"value": 42, "images": [b"drop-me"]},
                    is_error=False,
                ),
            ),
            turn=1,
        ),
    )
    ctx = _make_ctx(items=items, turn=2, limits=None)
    req = strategy.build_request(ctx)
    assert validate_request(req) > 0
    prefix = req.items[0].parts[0]
    suffix = req.items[0].parts[1]
    assert isinstance(prefix, TextPart) and prefix.cache_boundary is True
    assert isinstance(suffix, TextPart) and suffix.cache_boundary is False

    jsonl_lines = [line for line in prefix.text.splitlines() if line.startswith("{")]
    assert len(jsonl_lines) == 1
    tool_ev = json.loads(jsonl_lines[0])
    assert tool_ev == {
        "tool": {
            "turn": 1,
            "call_id": "t1",
            "name": "read_sensor",
            "arguments": {"key": "a"},
            "result": {"value": 42},
            "is_error": False,
            "assistant_note": "Reading sensor first.",
        }
    }
    current = json.loads(suffix.text.split("\n", 1)[1])
    assert current["turn"] == 2
    assert "limits" not in current
    assert "budget" not in current


def test_parallel_tool_images_preserved_empty_obs_stripped_and_no_stale_images() -> (
    None
):
    """Attach all images from parallel tool calls, strip empty observation tags, drop stale images."""
    strategy = ReconstructedHistoryStrategy()
    front_img = _PNG + b"-front"
    wrist_img = _PNG + b"-wrist"
    items_turn1 = (
        Item(
            role="user",
            parts=(
                TextPart(
                    'Inspect both cameras.\n<observation step="0" camera="cam_front">\n</observation>'
                ),
                ImagePart(data=_PNG + b"-init", label="init_cam"),
            ),
            turn=1,
        ),
        Item(
            role="assistant",
            parts=(
                ToolCallPart(call_id="c1", name="snap", arguments={"cam": "front"}),
                ToolCallPart(call_id="c2", name="snap", arguments={"cam": "wrist"}),
            ),
            turn=1,
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(call_id="c1", name="snap", content={"ok": True}),
                ImagePart(data=front_img, label="cam_front"),
            ),
            turn=1,
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(call_id="c2", name="snap", content={"ok": True}),
                ImagePart(data=wrist_img, label="cam_wrist"),
            ),
            turn=1,
        ),
    )

    req1 = strategy.build_request(_make_ctx(items=items_turn1, turn=2, limits=None))
    assert validate_request(req1) > 0
    prefix1, suffix1, *img_parts1 = req1.items[0].parts
    assert isinstance(prefix1, TextPart) and "<observation" not in prefix1.text
    assert [p.data for p in img_parts1 if isinstance(p, ImagePart)] == [
        front_img,
        wrist_img,
    ]
    assert [p.label for p in img_parts1 if isinstance(p, ImagePart)] == [
        "cam_front",
        "cam_wrist",
    ]
    assert isinstance(suffix1, TextPart)
    current1 = json.loads(suffix1.text.split("\n", 1)[1])
    assert current1["attached_images"] == ["cam_front", "cam_wrist"]

    # Subsequent text-only tool turn must NOT re-attach earlier cam_front/cam_wrist images.
    items_turn2 = (
        *items_turn1,
        Item(
            role="assistant",
            parts=(ToolCallPart(call_id="c3", name="read_text", arguments={}),),
            turn=2,
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(
                    call_id="c3", name="read_text", content={"status": "ok"}
                ),
            ),
            turn=2,
        ),
    )
    req2 = strategy.build_request(_make_ctx(items=items_turn2, turn=3, limits=None))
    assert validate_request(req2) > 0
    _, suffix2, *img_parts2 = req2.items[0].parts
    assert img_parts2 == []
    assert isinstance(suffix2, TextPart)
    current2 = json.loads(suffix2.text.split("\n", 1)[1])
    assert "attached_images" not in current2


def test_mixed_none_and_int_turns_preserve_insertion_order_and_tool_pairing() -> None:
    """Assistant with turn=None paired with tool turn=1 keeps arguments and assistant_note."""
    strategy = ReconstructedHistoryStrategy()
    items = (
        Item(role="user", parts=(TextPart("Inspect."),), turn=1),
        Item(
            role="assistant",
            parts=(
                TextPart("Checking sensor with note."),
                ToolCallPart(call_id="c1", name="read_sensor", arguments={"k": "v"}),
            ),
            turn=None,
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(
                    call_id="c1",
                    name="read_sensor",
                    content={"reading": 7},
                    is_error=False,
                ),
            ),
            turn=1,
        ),
    )
    req = strategy.build_request(_make_ctx(items=items, turn=2, limits=None))
    assert validate_request(req) > 0
    prefix = req.items[0].parts[0]
    assert isinstance(prefix, TextPart)
    jsonl_lines = [line for line in prefix.text.splitlines() if line.startswith("{")]
    assert len(jsonl_lines) == 1
    tool_ev = json.loads(jsonl_lines[0])
    assert tool_ev["tool"]["arguments"] == {"k": "v"}
    assert tool_ev["tool"]["assistant_note"] == "Checking sensor with note."
    assert tool_ev["tool"]["turn"] == 1


def test_latest_turn_images_survives_validation_retries_and_drops_on_text_turn() -> (
    None
):
    init_img = _PNG + b"-init"
    tool_img = _PNG + b"-tool"
    opening = _opening_item(
        "Inspect scene.",
        initial_images=(init_img,),
        initial_image_cameras=("front",),
        turn=1,
    )
    assert opening is not None
    bad_call_1 = Item(
        role="assistant",
        parts=(ToolCallPart(call_id="bad1", name="snap", arguments={}),),
        turn=1,
    )
    paired_retry_1 = _retry_item("bad args", [("bad1", "snap")], turn=1)
    malformed_retry_1 = _retry_item("bad format", [], turn=1)

    # Turn-1 validation retries preserve the opening image (paired and malformed).
    assert [
        p.data for p in _latest_turn_images((opening, bad_call_1, paired_retry_1))
    ] == [init_img]
    assert [p.data for p in _latest_turn_images((opening, malformed_retry_1))] == [
        init_img
    ]

    # Subsequent validation retries preserve the latest tool image (paired and malformed).
    snap_call = Item(
        role="assistant",
        parts=(ToolCallPart(call_id="c1", name="snap", arguments={}),),
        turn=1,
    )
    snap_result = _tool_return_item(
        tool_name="snap",
        tool_call_id="c1",
        text="ok",
        images=(tool_img,),
        image_envelope=("", ""),
        turn=1,
    )
    bad_call_2 = Item(
        role="assistant",
        parts=(ToolCallPart(call_id="bad2", name="move", arguments={}),),
        turn=2,
    )
    paired_retry_2 = _retry_item("invalid move", [("bad2", "move")], turn=2)
    malformed_retry_2 = _retry_item("invalid output", [], turn=2)

    assert [
        p.data
        for p in _latest_turn_images(
            (opening, snap_call, snap_result, bad_call_2, paired_retry_2)
        )
    ] == [tool_img]
    assert [
        p.data
        for p in _latest_turn_images(
            (opening, snap_call, snap_result, malformed_retry_2)
        )
    ] == [tool_img]

    # A later successful text-only tool turn drops the stale image.
    text_call = Item(
        role="assistant",
        parts=(ToolCallPart(call_id="c2", name="status", arguments={}),),
        turn=2,
    )
    text_result = _tool_return_item(
        tool_name="status",
        tool_call_id="c2",
        text="done",
        images=(),
        image_envelope=("", ""),
        turn=2,
    )
    assert (
        _latest_turn_images((opening, snap_call, snap_result, text_call, text_result))
        == ()
    )


def test_reconstructed_history_derives_attached_image_labels_without_mutating() -> None:
    strategy = ReconstructedHistoryStrategy()
    img_a = _PNG + b"-a"
    img_b = _PNG + b"-b"

    # Opening frame with empty ImagePart.label derives camera from <observation>.
    opening = _opening_item(
        "Inspect.",
        initial_images=(img_a,),
        initial_image_cameras=("overhead",),
        turn=1,
    )
    assert opening is not None
    req_open = strategy.build_request(_make_ctx(items=(opening,), turn=1, limits=None))
    open_img = req_open.items[0].parts[-1]
    assert isinstance(open_img, ImagePart) and open_img.label == ""
    open_ctx = json.loads(req_open.items[0].parts[1].text.split("\n", 1)[1])  # type: ignore[union-attr]
    assert open_ctx["attached_images"] == ["overhead"]

    # Tool return with 2 images derives "snap:0", "snap:1" without mutating ImagePart.
    snap_call = Item(
        role="assistant",
        parts=(ToolCallPart(call_id="c1", name="snap", arguments={}),),
        turn=1,
    )
    snap_multi = _tool_return_item(
        tool_name="snap",
        tool_call_id="c1",
        text="ok",
        images=(img_a, img_b),
        image_envelope=("", ""),
        turn=1,
    )
    req_multi = strategy.build_request(
        _make_ctx(items=(opening, snap_call, snap_multi), turn=2, limits=None)
    )
    multi_imgs = [p for p in req_multi.items[0].parts if isinstance(p, ImagePart)]
    assert [p.label for p in multi_imgs] == ["", ""]
    multi_ctx = json.loads(req_multi.items[0].parts[1].text.split("\n", 1)[1])  # type: ignore[union-attr]
    assert multi_ctx["attached_images"] == ["snap:0", "snap:1"]

    # Single unlabeled image without XML tags falls back to ToolResultPart.name / image_0.
    untagged_tool = Item(
        role="tool",
        parts=(
            ToolResultPart(call_id="c1", name="peek", content="ok"),
            ImagePart(data=img_a),
        ),
        turn=1,
    )
    req_single = strategy.build_request(
        _make_ctx(items=(opening, snap_call, untagged_tool), turn=2, limits=None)
    )
    single_ctx = json.loads(req_single.items[0].parts[1].text.split("\n", 1)[1])  # type: ignore[union-attr]
    assert single_ctx["attached_images"] == ["peek"]

    raw_user = Item(role="user", parts=(TextPart("raw"), ImagePart(data=img_a)), turn=1)
    req_raw = strategy.build_request(_make_ctx(items=(raw_user,), turn=1, limits=None))
    raw_ctx = json.loads(req_raw.items[0].parts[1].text.split("\n", 1)[1])  # type: ignore[union-attr]
    assert raw_ctx["attached_images"] == ["image_0"]
