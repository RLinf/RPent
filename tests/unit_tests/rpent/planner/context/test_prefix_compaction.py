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

"""Contracts for PrefixCompactionStrategy, VisionTokenConfig, and pure stdlib context."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from types import MappingProxyType

import pytest

from rpent.planner.context.history import ConversationHistory
from rpent.planner.context.prefix_compaction import (
    DEFAULT_PREFIX_COMPACTION,
    IMAGE_OMITTED,
    PrefixCompactionConfig,
    PrefixCompactionStrategy,
    VisionTokenConfig,
    count_image_tokens,
    item_images,
    next_prompt_tokens,
    request_token_size,
    smart_resize_dimensions,
)
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    Request,
    TokenBudget,
    TurnContext,
)
from rpent.planner.context.types import (
    ImagePart,
    InputTokenBudgetExceeded,
    Item,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
)

_SIMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Ping.",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
                "additionalProperties": False,
            },
        },
    }
]


def _fake_png(width: int, height: int, tag: bytes = b"") -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + ihdr
        + b"\x00\x00\x00\x00"
        + tag
    )


def test_count_image_tokens_reads_png_header_without_pil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)
    png_512 = _fake_png(512, 512)
    assert count_image_tokens(png_512) == (512 // 32) * (512 // 32)

    custom = VisionTokenConfig(
        patch_size=14, merge_size=2, min_pixels=784, max_pixels=1_000_000
    )
    assert custom(png_512) == count_image_tokens(png_512, config=custom)
    assert smart_resize_dimensions(0, 0, factor=32) == (32, 32)
    assert (
        count_image_tokens(b"not-a-png", config=VisionTokenConfig(fallback_tokens=123))
        == 123
    )


def test_prefix_compaction_prunes_old_images_and_thinking_then_slides_safely() -> None:
    img0 = _fake_png(64, 64, b"0")
    img1 = _fake_png(64, 64, b"1")
    img2 = _fake_png(64, 64, b"2")
    img3 = _fake_png(64, 64, b"3")

    items: list[Item] = [
        Item(
            role="user",
            parts=(TextPart("Start."), ImagePart(data=img0, media_type="image/png")),
        )
    ]
    for idx, img in enumerate((img1, img2, img3), start=1):
        items.append(
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(f"thought {idx}"),
                    ToolCallPart(call_id=f"c{idx}", name="ping", arguments={"x": idx}),
                ),
            )
        )
        items.append(
            Item(
                role="tool",
                parts=(
                    ToolResultPart(call_id=f"c{idx}", name="ping", content=f"ok {idx}"),
                    ImagePart(data=img, media_type="image/png"),
                ),
            )
        )
    req = Request(system="System.", items=tuple(items))

    # Tier-1 prunes older images (retaining opening + newest 1) and older thinking.
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=4096,
        max_fraction=None,
        max_tokens=10_000,
        keep_recent_images=1,
        keep_recent_thinking=1,
        preserve_opening_images=True,
    )
    compacted = PrefixCompactionStrategy(cfg, tools=_SIMPLE_TOOLS).build_request(
        TurnContext(
            turn=1,
            system_prompt=req.system,
            items=req.items,
            tools=_SIMPLE_TOOLS,
            force_compact=True,
        )
    )
    kept_imgs = [img for item in compacted.items for img in item_images(item)]
    assert kept_imgs == [img0, img3]
    assert any(
        isinstance(part, TextPart) and part.text == IMAGE_OMITTED
        for item in compacted.items
        for part in item.parts
    )
    thinking_parts = [
        part.text
        for item in compacted.items
        for part in item.parts
        if isinstance(part, ThinkingPart)
    ]
    assert thinking_parts == ["thought 3"]

    # Tier-2 sliding window preserves opening user message and tool call/result pairing.
    slide_cfg = PrefixCompactionConfig(
        max_messages=4,
        keep_messages=1,
        context_window=4096,
        max_fraction=None,
        max_tokens=None,
        keep_recent_images=0,
        keep_recent_thinking=0,
        preserve_first_user_message=True,
    )
    slid = PrefixCompactionStrategy(slide_cfg, tools=_SIMPLE_TOOLS).build_request(
        TurnContext(
            turn=1,
            system_prompt=req.system,
            items=req.items,
            tools=_SIMPLE_TOOLS,
        )
    )
    assert [item.role for item in slid.items] == ["user", "assistant", "tool"]
    assert next_prompt_tokens(req, _SIMPLE_TOOLS, last_usage=500) > 500


def test_default_prefix_compaction_scales_with_window_and_validates_config() -> None:
    assert DEFAULT_PREFIX_COMPACTION.max_messages is None
    assert DEFAULT_PREFIX_COMPACTION.keep_messages == 6
    assert DEFAULT_PREFIX_COMPACTION.keep_recent_images == 2
    assert DEFAULT_PREFIX_COMPACTION.keep_recent_thinking == 2
    assert DEFAULT_PREFIX_COMPACTION.context_window == 64_000
    assert DEFAULT_PREFIX_COMPACTION.max_fraction == 0.75
    assert DEFAULT_PREFIX_COMPACTION.max_tokens is None
    assert DEFAULT_PREFIX_COMPACTION.resolve_token_limit(None) == 48_000
    assert DEFAULT_PREFIX_COMPACTION.resolve_token_limit(128_000) == 96_000

    for bad_kwargs in (
        {"keep_messages": True},
        {"keep_messages": 0},
        {"keep_recent_images": True},
        {"keep_recent_images": -1},
        {"keep_recent_thinking": False},
        {"keep_recent_thinking": -1},
        {"max_messages": True},
        {"max_messages": 0},
        {"max_tokens": True},
        {"max_tokens": 0},
        {"context_window": True},
        {"context_window": 0},
        {"max_fraction": True},
        {"max_fraction": 0.0},
        {"max_fraction": 1.1},
        {"max_fraction": math.nan},
        {"max_fraction": math.inf},
    ):
        with pytest.raises(ValueError):
            PrefixCompactionConfig(**bad_kwargs)


def test_nested_mapping_proxy_tools_do_not_crash_token_size_or_build_request() -> None:
    frozen_tools = (
        MappingProxyType(
            {
                "type": "function",
                "function": MappingProxyType(
                    {
                        "name": "ping",
                        "parameters": MappingProxyType(
                            {"type": "object", "properties": MappingProxyType({})}
                        ),
                    }
                ),
            }
        ),
    )
    items = (Item(role="user", parts=(TextPart("go"),)),)
    req = Request(system="Sys.", items=items)
    tokens, chars = request_token_size(req, frozen_tools)
    assert tokens > 0 and chars > 0
    built = PrefixCompactionStrategy(DEFAULT_PREFIX_COMPACTION).build_request(
        TurnContext(
            turn=1,
            system_prompt="Sys.",
            items=items,
            tools=frozen_tools,
            budget=TokenBudget(window=128_000),
        )
    )
    assert built.items == items


def test_force_compact_drops_images_when_limit_is_none() -> None:
    img = _fake_png(64, 64, b"img")
    items = (Item(role="user", parts=(TextPart("look"), ImagePart(data=img))),)
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=1,
        context_window=None,
        max_fraction=None,
        max_tokens=None,
        keep_recent_images=1,
        keep_recent_thinking=1,
        preserve_opening_images=True,
    )
    compacted = PrefixCompactionStrategy(cfg).build_request(
        TurnContext(turn=1, system_prompt="Sys.", items=items, force_compact=True)
    )
    assert item_images(compacted.items[0]) == ()
    assert any(
        isinstance(p, TextPart) and p.text == IMAGE_OMITTED
        for p in compacted.items[0].parts
    )


def test_short_thinking_drop_succeeds_via_char_tie_breaker() -> None:
    items = (
        Item(role="user", parts=(TextPart("go"),)),
        Item(
            role="assistant",
            parts=(
                ThinkingPart("r1"),
                ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
            ),
        ),
        Item(
            role="tool",
            parts=(ToolResultPart(call_id="c1", name="ping", content="ok"),),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=1,
        context_window=None,
        max_fraction=None,
        max_tokens=None,
        keep_recent_images=0,
        keep_recent_thinking=0,
    )
    compacted = PrefixCompactionStrategy(cfg).build_request(
        TurnContext(turn=1, system_prompt="Sys.", items=items, force_compact=True)
    )
    assert not any(
        isinstance(part, ThinkingPart)
        for item in compacted.items
        for part in item.parts
    )


def test_ctx_tools_empty_tuple_overrides_self_tools_while_none_falls_back() -> None:
    big_tools = [
        {
            "type": "function",
            "function": {"name": "huge", "description": "x" * 400},
        }
    ]
    items = (
        Item(role="user", parts=(TextPart("go"),)),
        Item(
            role="assistant",
            parts=(
                ThinkingPart("thought"),
                ToolCallPart(call_id="c1", name="ping", arguments={}),
            ),
        ),
        Item(
            role="tool",
            parts=(ToolResultPart(call_id="c1", name="ping", content="ok"),),
        ),
    )
    # Limit fits without big_tools, exceeds with big_tools.
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=1,
        context_window=4096,
        max_fraction=None,
        max_tokens=80,
        keep_recent_images=0,
        keep_recent_thinking=0,
    )
    strategy = PrefixCompactionStrategy(cfg, tools=big_tools)
    with_fallback = strategy.build_request(
        TurnContext(turn=1, system_prompt="Sys.", items=items, tools=None)
    )
    assert not any(
        isinstance(p, ThinkingPart) for item in with_fallback.items for p in item.parts
    )

    with_override = strategy.build_request(
        TurnContext(turn=1, system_prompt="Sys.", items=items, tools=())
    )
    assert any(
        isinstance(p, ThinkingPart) for item in with_override.items for p in item.parts
    )


def test_tier3_emergency_prune_drops_thinking_even_with_tiny_image() -> None:
    tiny_img = _fake_png(32, 32, b"tiny")
    items = (
        Item(
            role="user",
            parts=(TextPart("start"), ImagePart(data=tiny_img, media_type="image/png")),
        ),
        Item(
            role="assistant",
            parts=(
                ThinkingPart("r1"),
                ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
            ),
        ),
        Item(
            role="tool",
            parts=(ToolResultPart(call_id="c1", name="ping", content="ok"),),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=4096,
        max_fraction=None,
        max_tokens=100_000,
        keep_recent_images=2,
        keep_recent_thinking=2,
        preserve_opening_images=True,
    )
    # Tiny <4-token image must NOT prevent Tier-3 from dropping thinking first.
    strategy = PrefixCompactionStrategy(cfg, count_image_tokens_fn=lambda _raw: 2)
    compacted = strategy.build_request(
        TurnContext(turn=1, system_prompt="Sys.", items=items, force_compact=True)
    )
    assert not any(
        isinstance(part, ThinkingPart)
        for item in compacted.items
        for part in item.parts
    )
    # Replacing a 2-token image with "[image omitted]" (~4 tokens) would grow the prompt.
    assert item_images(compacted.items[0]) == (tiny_img,)


def test_prefix_compaction_exposes_token_counters() -> None:
    def _count_text(text: str) -> int:
        return len(text)

    def _count_image(raw: bytes) -> int:
        return len(raw)

    strategy = PrefixCompactionStrategy(
        DEFAULT_PREFIX_COMPACTION,
        count_text=_count_text,
        count_image_tokens_fn=_count_image,
    )
    assert strategy.token_counters() == (_count_text, _count_image)


def test_text_token_estimation_does_not_hash_prefix_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_hash(_part: object) -> str:
        raise AssertionError("text chunk extraction must not hash image payloads")

    monkeypatch.setattr(
        "rpent.planner.context.prefix_compaction.placeholder_image_url", _no_hash
    )
    img = _fake_png(128, 128, b"a")
    req = Request(
        system="Sys.",
        items=(
            Item(role="user", parts=(TextPart("Go"), ImagePart(data=img))),
            Item(
                role="assistant",
                parts=(ToolCallPart(call_id="c1", name="act", arguments={}),),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c1", name="act", content='["ok"]'),
                    ImagePart(data=img),
                ),
            ),
        ),
    )
    assert next_prompt_tokens(req, _SIMPLE_TOOLS, last_usage=500) > 500


def test_planner_context_stays_pure_stdlib_without_tools_or_jsonschema() -> None:
    code = (
        "import json, sys; "
        "import rpent.planner.context, rpent.planner.context.prefix_compaction; "
        "forbidden = ('rpent.tools', 'jsonschema', 'openai', 'pydantic_ai', 'PIL', 'numpy'); "
        "loaded = sorted(m for m in forbidden if m in sys.modules); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert json.loads(proc.stdout) == []


def test_prefix_compaction_preserves_opening_image_single_item_not_forced() -> None:
    img = _fake_png(64, 64, b"opening")
    items = (Item(role="user", parts=(TextPart("look"), ImagePart(data=img))),)
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=1,
        context_window=100,
        max_fraction=0.5,
        keep_recent_images=0,
        keep_recent_thinking=0,
        preserve_opening_images=False,
    )
    result = PrefixCompactionStrategy(cfg).build_request(
        TurnContext(
            turn=1,
            system_prompt="Sys.",
            items=items,
            current_tokens=99_999,
            force_compact=False,
        )
    )
    assert result.items == items
    assert item_images(result.items[0]) == (img,)


def test_force_compact_skips_step2_image_drop_when_step1_thinking_reaches_limit() -> (
    None
):
    open_img = _fake_png(128, 128, b"open")
    recent_img = _fake_png(128, 128, b"recent")
    items = (
        Item(
            role="user",
            parts=(
                TextPart("Start."),
                ImagePart(data=open_img, media_type="image/png"),
            ),
        ),
        Item(
            role="assistant",
            parts=(
                ThinkingPart("reasoning " * 80),
                ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
            ),
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(call_id="c1", name="ping", content="ok"),
                ImagePart(data=recent_img, media_type="image/png"),
            ),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=6,
        context_window=1000,
        max_fraction=1.0,
        max_tokens=1000,
        keep_recent_images=2,
        keep_recent_thinking=2,
        preserve_opening_images=True,
    )
    # 1050 is slightly above limit (1000); dropping ~200 thinking tokens brings it under 1000.
    compacted = PrefixCompactionStrategy(cfg).build_request(
        TurnContext(
            turn=2,
            system_prompt="Sys.",
            items=items,
            current_tokens=1050,
            force_compact=True,
        )
    )
    assert not any(
        isinstance(part, ThinkingPart)
        for item in compacted.items
        for part in item.parts
    )
    kept_imgs = [img for item in compacted.items for img in item_images(item)]
    assert kept_imgs == [open_img, recent_img]
    assert not any(
        isinstance(part, TextPart) and part.text == IMAGE_OMITTED
        for item in compacted.items
        for part in item.parts
    )


def test_history_build_turn_request_falls_back_to_strategy_tools() -> None:
    big_tools = [
        {
            "type": "function",
            "function": {"name": "huge", "description": "x" * 400},
        }
    ]
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=1,
        context_window=4096,
        max_fraction=None,
        max_tokens=80,
        keep_recent_images=0,
        keep_recent_thinking=0,
    )
    history = ConversationHistory(
        system_prompt="Sys.",
        tools=None,
        strategy=PrefixCompactionStrategy(cfg, tools=big_tools),
    )
    history.append_opening("go")
    history.append_assistant(
        reasoning_content="thought to drop",
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "ping", "arguments": "{}"},
            }
        ],
        turn=1,
    )
    history.append_tool_result(tool_name="ping", tool_call_id="c1", text="ok", turn=1)
    req, compacted = history.build_turn_request(turn=2)
    assert compacted is True
    assert not any(
        isinstance(part, ThinkingPart) for item in req.items for part in item.parts
    )


def test_cjk_enforce_window_attempts_force_compact_and_non_shrinking_rolls_back() -> (
    None
):
    seen_force_flags: list[bool] = []

    class _RecordingPrefixStrategy(PrefixCompactionStrategy):
        def build_request(self, ctx: TurnContext) -> Request:
            seen_force_flags.append(ctx.force_compact)
            return super().build_request(ctx)

    # 15_000 CJK chars = 45_000 UTF-8 bytes -> ~15_000 tokens in validate_request,
    # exceeding context_window=10_000 even though chars/4 (~3_750) is below 7_500.
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=6,
        context_window=10_000,
        max_fraction=0.75,
        keep_recent_images=2,
        keep_recent_thinking=2,
    )
    history = ConversationHistory(
        system_prompt="Sys.",
        strategy=_RecordingPrefixStrategy(cfg),
        context_window=10_000,
    )
    history.append_opening("你" * 15_000)
    with pytest.raises(InputTokenBudgetExceeded):
        history.build_turn_request(turn=1, enforce_window=True)
    assert seen_force_flags == [False, True]

    # Non-shrinking force=True candidate rolls back BEFORE validate_request.
    class _NonShrinkingInvalidStrategy(BaseContextStrategy):
        name = "non_shrinking_invalid"

        def build_request(self, ctx: TurnContext) -> Request:
            if ctx.force_compact:
                # Structurally invalid AND larger than the original request.
                return Request(
                    system=ctx.system_prompt,
                    items=(
                        Item(
                            role="assistant",
                            parts=(TextPart("x" * 200),),
                            turn=1,
                        ),
                    ),
                )
            return Request(system=ctx.system_prompt, items=ctx.items)

    rollback_history = ConversationHistory(
        system_prompt="Sys.",
        strategy=_NonShrinkingInvalidStrategy(),
    )
    rollback_history.append_opening("hi")
    orig_items = list(rollback_history.items)
    req, compacted = rollback_history.build_turn_request(turn=1, force=True)
    assert compacted is False
    assert rollback_history.compaction_count == 0
    assert rollback_history.items == orig_items
    assert req.items == tuple(orig_items)


def test_history_append_cell_and_cell_summary_messages_defensive_copies() -> None:
    history = ConversationHistory(system_prompt="Sys.")
    ext_call: dict[str, object] = {
        "tool": "move",
        "arguments": {"nested": [1, 2]},
        "result": {"ok": True},
    }
    history.append_cell(
        cell_id=1,
        turn=1,
        code="robo.move(dx=0.1)",
        calls=[ext_call],
        stop_reason="completed",
    )
    ext_call["tool"] = "MUTATED"
    ext_call["arguments"]["nested"].append(999)  # type: ignore[index,union-attr]
    ext_call["result"]["ok"] = False  # type: ignore[index]

    tool_item = history.items[1]
    assert isinstance(tool_item.parts[0], ToolResultPart)
    stored_call = tool_item.parts[0].content["calls"][0]
    assert stored_call["tool"] == "move"
    assert stored_call["arguments"]["nested"] == [1, 2]
    assert stored_call["result"]["ok"] is True

    summaries = history.cell_summary_messages()
    assert len(summaries) == 1
    summaries[0]["code"] = "MUTATED"
    summaries[0]["stop_reason"] = "MUTATED"

    fresh = history.cell_summary_messages()
    assert fresh[0]["code"] == "robo.move(dx=0.1)"
    assert fresh[0]["stop_reason"] == "completed"


def test_build_turn_request_force_enforce_window_raises_when_still_over_budget() -> (
    None
):
    """force=True + enforce_window=True raises InputTokenBudgetExceeded if still over window."""
    # Case 1: uncompactable single item exceeds context_window.
    history = ConversationHistory(
        system_prompt="Sys.",
        strategy=PrefixCompactionStrategy(
            PrefixCompactionConfig(
                max_messages=None,
                keep_messages=1,
                context_window=20,
                max_fraction=0.75,
                keep_recent_images=0,
                keep_recent_thinking=0,
            )
        ),
        context_window=20,
    )
    history.append_opening("x" * 400)
    with pytest.raises(InputTokenBudgetExceeded):
        history.build_turn_request(turn=1, force=True, enforce_window=True)

    # Case 2: force=True shrinks items (drops thinking) yet result still exceeds context_window.
    history2 = ConversationHistory(
        system_prompt="Sys.",
        strategy=PrefixCompactionStrategy(
            PrefixCompactionConfig(
                max_messages=None,
                keep_messages=2,
                context_window=50,
                max_fraction=0.75,
                keep_recent_images=0,
                keep_recent_thinking=0,
            )
        ),
        context_window=50,
    )
    history2.append_opening("z" * 400)
    history2.append_assistant(
        reasoning_content="thought " * 20,
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "ping", "arguments": "{}"},
            }
        ],
        turn=1,
    )
    history2.append_tool_result(tool_name="ping", tool_call_id="c1", text="ok", turn=1)
    with pytest.raises(InputTokenBudgetExceeded):
        history2.build_turn_request(turn=2, force=True, enforce_window=True)


def test_record_usage_anchor_prices_new_items_after_no_code_turn() -> None:
    """Anchored next_prompt_tokens prices a no_code note + observation appended after usage."""
    from rpent.planner.context.types import ObservationSnapshot

    seen_tokens: list[int | None] = []

    class _SpyStrategy(PrefixCompactionStrategy):
        def build_request(self, ctx: TurnContext) -> Request:
            seen_tokens.append(ctx.current_tokens)
            return super().build_request(ctx)

    history = ConversationHistory(
        system_prompt="Sys.",
        tools=_SIMPLE_TOOLS,
        strategy=_SpyStrategy(
            PrefixCompactionConfig(
                max_messages=None,
                keep_messages=6,
                context_window=64_000,
                max_fraction=0.75,
                keep_recent_images=2,
                keep_recent_thinking=2,
            )
        ),
    )
    history.append_opening("Start task.")
    history.append_assistant(
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "ping", "arguments": '{"x":1}'},
            }
        ],
        turn=1,
    )
    history.append_tool_result(tool_name="ping", tool_call_id="c1", text="ok", turn=1)
    history.record_usage(200)
    anchor = len(history.items)

    # Simulate a no_code turn (note appended, NO new record_usage) followed by a new observation.
    note_text = "pondering " * 80
    history.append_note(2, note_text)
    history.append_turn_observation(
        ObservationSnapshot(state={"step": 2, "note": "fresh"}),
        turn=3,
    )
    req = Request(system=history.rendered_system, items=tuple(history.items))
    expected_anchored = next_prompt_tokens(
        req, _SIMPLE_TOOLS, last_usage=200, anchor_items=anchor
    )
    unanchored = next_prompt_tokens(req, _SIMPLE_TOOLS, last_usage=200)
    assert expected_anchored > unanchored

    history.build_turn_request(turn=3)
    assert seen_tokens == [expected_anchored]


def test_record_usage_pure_input_before_assistant_and_obs_no_double_count() -> None:
    """Real loop records pure input_tokens BEFORE assistant output + next obs."""
    from rpent.planner.context.types import ObservationSnapshot

    seen_tokens: list[int | None] = []

    class _SpyStrategy(PrefixCompactionStrategy):
        def build_request(self, ctx: TurnContext) -> Request:
            seen_tokens.append(ctx.current_tokens)
            return super().build_request(ctx)

    history = ConversationHistory(
        system_prompt="Sys.",
        tools=_SIMPLE_TOOLS,
        strategy=_SpyStrategy(
            PrefixCompactionConfig(
                max_messages=None,
                keep_messages=6,
                context_window=64_000,
                max_fraction=0.75,
                keep_recent_images=2,
                keep_recent_thinking=2,
            )
        ),
    )
    history.append_opening("Start task.")
    # Real loop calls record_usage(input_tokens=101) BEFORE appending the assistant output
    # (4000 chars ~ 1000 tokens) and the next observation (400 chars ~ 100 tokens).
    history.record_usage(101)
    history.append_assistant(content="a" * 4000, turn=1)
    history.append_turn_observation(
        ObservationSnapshot(state=None, text="o" * 400),
        turn=2,
    )
    history.build_turn_request(turn=2)
    assert seen_tokens == [1201]

    # Empty-history anchor_items=0 is distinct from reset (None).
    empty_history = ConversationHistory(
        system_prompt="Sys.",
        tools=_SIMPLE_TOOLS,
        strategy=_SpyStrategy(
            PrefixCompactionConfig(
                max_messages=None,
                keep_messages=6,
                context_window=64_000,
                max_fraction=0.75,
                keep_recent_images=2,
                keep_recent_thinking=2,
            )
        ),
    )
    assert empty_history._last_usage_item_count is None
    empty_history.record_usage(100)
    assert empty_history._last_usage_item_count == 0
    empty_history.append_opening("x" * 400)
    empty_history.build_turn_request(turn=1)
    assert seen_tokens[-1] is not None and seen_tokens[-1] >= 199


def test_force_compact_limit_none_skips_step2_image_drop_when_step1_drops_thinking() -> (
    None
):
    """With limit=None, force_compact skips Step 2 image drop when Step 1 drops thinking."""
    open_img = _fake_png(128, 128, b"open")
    recent_img = _fake_png(128, 128, b"recent")
    items = (
        Item(
            role="user",
            parts=(
                TextPart("Start."),
                ImagePart(data=open_img, media_type="image/png"),
            ),
        ),
        Item(
            role="assistant",
            parts=(
                ThinkingPart("reasoning " * 40),
                ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
            ),
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(call_id="c1", name="ping", content="ok"),
                ImagePart(data=recent_img, media_type="image/png"),
            ),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=6,
        context_window=None,
        max_fraction=None,
        max_tokens=None,
        keep_recent_images=2,
        keep_recent_thinking=2,
        preserve_opening_images=True,
    )
    compacted = PrefixCompactionStrategy(cfg).build_request(
        TurnContext(turn=2, system_prompt="Sys.", items=items, force_compact=True)
    )
    assert not any(
        isinstance(part, ThinkingPart)
        for item in compacted.items
        for part in item.parts
    )
    kept_imgs = [img for item in compacted.items for img in item_images(item)]
    assert kept_imgs == [open_img, recent_img]
    assert not any(
        isinstance(part, TextPart) and part.text == IMAGE_OMITTED
        for item in compacted.items
        for part in item.parts
    )
