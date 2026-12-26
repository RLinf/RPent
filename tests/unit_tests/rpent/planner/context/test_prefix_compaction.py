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
import struct
import subprocess
import sys

import pytest

from rpent.planner.context.prefix_compaction import (
    DEFAULT_PREFIX_COMPACTION,
    IMAGE_OMITTED,
    PrefixCompactionConfig,
    PrefixCompactionStrategy,
    VisionTokenConfig,
    count_image_tokens,
    item_images,
    next_prompt_tokens,
    smart_resize_dimensions,
)
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    ExecutionLimits,
    MessageContext,
    Request,
    TokenBudget,
    TurnContext,
)
from rpent.planner.context.types import (
    HistoryStore,
    ImagePart,
    Item,
    ObservationSnapshot,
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
    strategy = PrefixCompactionStrategy(cfg, tools=_SIMPLE_TOOLS)
    assert isinstance(strategy, BaseContextStrategy)
    assert strategy.context_type is MessageContext

    compacted = strategy.build_request(
        MessageContext(
            request=req,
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
        MessageContext(request=req)
    )
    assert [item.role for item in slid.items] == ["user", "assistant", "tool"]
    assert next_prompt_tokens(req, _SIMPLE_TOOLS, last_usage=500) > 500


def test_prefix_compaction_token_limits_and_no_trigger_identity() -> None:
    default_strategy = PrefixCompactionStrategy()
    assert DEFAULT_PREFIX_COMPACTION.max_tokens is None
    assert default_strategy._token_limit(None) == 48_000
    assert default_strategy.config.resolve_token_limit(None) == 48_000
    assert default_strategy._token_limit(TokenBudget(window=262_144)) == 196_608
    assert default_strategy.config.resolve_token_limit(262_144) == 196_608

    capped = PrefixCompactionStrategy(
        PrefixCompactionConfig(
            max_messages=None,
            context_window=64_000,
            max_fraction=0.75,
            max_tokens=32_000,
        )
    )
    assert capped._token_limit(TokenBudget(window=262_144)) == 32_000
    assert capped.config.resolve_token_limit(262_144) == 32_000

    msgs = (Item(role="user", parts=(TextPart("hello"),)),)
    req = Request(system="sys", items=msgs)
    out = default_strategy.build_request(
        MessageContext(
            request=req,
            budget=TokenBudget(window=262_144),
        )
    )
    assert out.items is msgs


def test_prefix_compaction_turn_zero_force_compact_and_zero_saved_noop() -> None:
    big_img = _fake_png(512, 512, b"big")
    msgs = (
        Item(
            role="user",
            parts=(TextPart("Start."), ImagePart(data=big_img, media_type="image/png")),
        ),
    )
    strategy = PrefixCompactionStrategy()
    compacted = strategy.build_request(
        MessageContext(
            request=Request(system="sys", items=msgs),
            force_compact=True,
        )
    )
    assert compacted.items != msgs
    assert any(
        isinstance(part, TextPart) and part.text == IMAGE_OMITTED
        for part in compacted.items[0].parts
    )

    text_only = (Item(role="user", parts=(TextPart("Cannot shrink"),)),)
    text_req = Request(system="sys", items=text_only)
    noop = strategy.build_request(
        MessageContext(
            request=text_req,
            force_compact=True,
        )
    )
    assert noop.items is text_only


def test_prefix_compaction_force_compact_triggers_emergency_prune_when_still_over_limit() -> (
    None
):
    opening_img = _fake_png(512, 512, b"open")
    recent_img = _fake_png(256, 256, b"recent")
    msgs = (
        Item(
            role="user",
            parts=(
                TextPart("Start."),
                ImagePart(data=opening_img, media_type="image/png"),
            ),
        ),
        Item(
            role="assistant",
            parts=(
                ThinkingPart(text="older thought " * 20),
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
        context_window=4096,
        max_fraction=None,
        max_tokens=100,
        keep_recent_images=1,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    strategy = PrefixCompactionStrategy(cfg)
    compacted = strategy.build_request(
        MessageContext(
            request=Request(system="sys", items=msgs),
            budget=TokenBudget(window=4096),
            current_tokens=5000,
            force_compact=True,
        )
    )
    # Normal prune drops the older thinking (saved > 0) while still > limit (100),
    # so emergency prune must run and drop both opening and recent images as well.
    assert [img for item in compacted.items for img in item_images(item)] == []
    assert not any(
        isinstance(part, ThinkingPart)
        for item in compacted.items
        for part in item.parts
    )


def test_prefix_compaction_force_compact_runs_emergency_prune_even_after_sliding_short_messages() -> (
    None
):
    opening_img = _fake_png(512, 512, b"open")
    recent_img = _fake_png(256, 256, b"recent")
    msgs = (
        Item(
            role="user",
            parts=(
                TextPart("Start."),
                ImagePart(data=opening_img, media_type="image/png"),
            ),
        ),
        Item(
            role="assistant",
            parts=(ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),),
        ),
        Item(
            role="tool",
            parts=(ToolResultPart(call_id="c1", name="ping", content="ok"),),
        ),
        Item(
            role="assistant",
            parts=(ToolCallPart(call_id="c2", name="ping", arguments={"x": 2}),),
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(call_id="c2", name="ping", content="ok"),
                ImagePart(data=recent_img, media_type="image/png"),
            ),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=4096,
        max_fraction=None,
        max_tokens=100,
        keep_recent_images=1,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    strategy = PrefixCompactionStrategy(cfg)
    compacted = strategy.build_request(
        MessageContext(
            request=Request(system="sys", items=msgs),
            turn=2,
            budget=TokenBudget(window=4096),
            current_tokens=5000,
            force_compact=True,
        )
    )
    assert len(compacted.items) < len(msgs)
    assert [img for item in compacted.items for img in item_images(item)] == []


def test_prefix_compaction_token_trigger_matches_token_limit_consistently() -> None:
    cfg_cap_gt_frac = PrefixCompactionConfig(
        context_window=10_000,
        max_fraction=0.5,
        max_tokens=8_000,
    )
    strat_cap_gt_frac = PrefixCompactionStrategy(cfg_cap_gt_frac)
    assert cfg_cap_gt_frac.token_trigger == 5_000
    assert cfg_cap_gt_frac.resolve_token_limit() == 5_000
    assert strat_cap_gt_frac._token_limit(None) == 5_000
    assert (
        cfg_cap_gt_frac.resolve_token_limit(10_000)
        == strat_cap_gt_frac._token_limit(TokenBudget(window=10_000))
        == 5_000
    )
    assert (
        cfg_cap_gt_frac.resolve_token_limit(20_000)
        == strat_cap_gt_frac._token_limit(TokenBudget(window=20_000))
        == 8_000
    )

    cfg_no_frac = PrefixCompactionConfig(
        context_window=10_000,
        max_fraction=None,
        max_tokens=6_000,
    )
    strat_no_frac = PrefixCompactionStrategy(cfg_no_frac)
    assert cfg_no_frac.token_trigger == 6_000
    assert cfg_no_frac.resolve_token_limit() == 6_000
    assert strat_no_frac._token_limit(None) == 6_000
    assert (
        cfg_no_frac.resolve_token_limit(4_000)
        == strat_no_frac._token_limit(TokenBudget(window=4_000))
        == 6_000
    )
    assert (
        cfg_no_frac.resolve_token_limit(12_000)
        == strat_no_frac._token_limit(TokenBudget(window=12_000))
        == 6_000
    )

    cfg_no_max = PrefixCompactionConfig(
        context_window=10_000,
        max_fraction=0.7,
        max_tokens=None,
    )
    strat_no_max = PrefixCompactionStrategy(cfg_no_max)
    assert cfg_no_max.token_trigger == 7_000
    assert cfg_no_max.resolve_token_limit() == 7_000
    assert strat_no_max._token_limit(None) == 7_000
    assert (
        cfg_no_max.resolve_token_limit(20_000)
        == strat_no_max._token_limit(TokenBudget(window=20_000))
        == 14_000
    )


def test_prefix_compaction_non_force_rejects_negative_or_zero_net_token_savings() -> (
    None
):
    opening_img = _fake_png(32, 32, b"open")
    tiny_img = _fake_png(32, 32, b"tiny")
    msgs = (
        Item(
            role="user",
            parts=(
                TextPart("Start."),
                ImagePart(data=opening_img, media_type="image/png"),
            ),
        ),
        Item(
            role="assistant",
            parts=(ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),),
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart(call_id="c1", name="ping", content="ok"),
                ImagePart(data=tiny_img, media_type="image/png"),
            ),
        ),
    )
    req = Request(system="sys", items=msgs)
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=4,
        context_window=4096,
        max_fraction=None,
        max_tokens=10,
        keep_recent_images=0,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    strategy = PrefixCompactionStrategy(cfg, count_image_tokens_fn=lambda _raw: 1)
    out = strategy.build_request(
        MessageContext(
            request=req,
            budget=TokenBudget(window=4096),
            current_tokens=100,
            force_compact=False,
        )
    )
    assert out is req
    assert not any(
        isinstance(part, TextPart) and part.text == IMAGE_OMITTED
        for item in out.items
        for part in item.parts
    )
    assert [img for item in out.items for img in item_images(item)] == [
        opening_img,
        tiny_img,
    ]


def test_prefix_compaction_composes_with_event_sourced_strategy_request() -> None:
    from rpent.planner.context.reconstructed_history import ReconstructedHistoryStrategy

    obs_img = _fake_png(512, 512, b"obs")
    event_req = ReconstructedHistoryStrategy().build_request(
        TurnContext(
            turn=1,
            task_prompt="Pick up the cup.",
            system_prompt="sys",
            events=HistoryStore(),
            observation=ObservationSnapshot(
                state=None,
                text="cup on table",
                images=(ImagePart(data=obs_img, label="top"),),
            ),
            limits=ExecutionLimits(max_turns=5, code_timeout_s=10.0, code_max_calls=3),
            budget=TokenBudget(window=4096),
            extra_instruction=None,
        )
    )
    compacted = PrefixCompactionStrategy().build_request(
        MessageContext(
            request=event_req,
            force_compact=True,
        )
    )
    assert compacted.system == event_req.system
    assert [img for item in compacted.items for img in item_images(item)] == []
    assert any(
        isinstance(part, TextPart) and "Pick up the cup." in part.text
        for item in compacted.items
        for part in item.parts
    )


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
