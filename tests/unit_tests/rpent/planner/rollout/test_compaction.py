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

"""Contracts for Rollout PrefixCompactionStrategy, VisionTokenConfig, and pure stdlib compaction."""

from __future__ import annotations

import json
import struct
import subprocess
import sys

import pytest

from rpent.planner.rollout import (
    PrefixCompactionConfig,
    PrefixCompactionStrategy,
    RolloutItem,
    RolloutRequest,
    VisionTokenConfig,
    next_prompt_tokens,
)
from rpent.planner.rollout.compaction import (
    IMAGE_OMITTED,
    ImagePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    count_image_tokens,
    item_images,
    smart_resize_dimensions,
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

    items: list[RolloutItem] = [
        RolloutItem(
            role="user",
            parts=(TextPart("Start."), ImagePart(data=img0, media_type="image/png")),
        )
    ]
    for idx, img in enumerate((img1, img2, img3), start=1):
        items.append(
            RolloutItem(
                role="assistant",
                parts=(
                    ThinkingPart(f"thought {idx}"),
                    ToolCallPart(call_id=f"c{idx}", name="ping", arguments={"x": idx}),
                ),
            )
        )
        items.append(
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id=f"c{idx}", name="ping", content=f"ok {idx}"),
                    ImagePart(data=img, media_type="image/png"),
                ),
            )
        )
    req = RolloutRequest(system="System.", items=tuple(items))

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
    compacted = PrefixCompactionStrategy(cfg, tools=_SIMPLE_TOOLS).compact_request(
        req, force=True
    )
    assert compacted is not None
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
    slid = PrefixCompactionStrategy(slide_cfg, tools=_SIMPLE_TOOLS).compact_request(req)
    assert slid is not None
    assert [item.role for item in slid.items] == ["user", "assistant", "tool"]
    assert next_prompt_tokens(req, _SIMPLE_TOOLS, last_usage=500) > 500


def test_text_token_estimation_does_not_hash_prefix_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_hash(_part: object) -> str:
        raise AssertionError("text chunk extraction must not hash image payloads")

    monkeypatch.setattr(
        "rpent.planner.rollout.compaction.placeholder_image_url", _no_hash
    )
    img = _fake_png(128, 128, b"a")
    req = RolloutRequest(
        system="Sys.",
        items=(
            RolloutItem(role="user", parts=(TextPart("Go"), ImagePart(data=img))),
            RolloutItem(
                role="assistant",
                parts=(ToolCallPart(call_id="c1", name="act", arguments={}),),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c1", name="act", content='["ok"]'),
                    ImagePart(data=img),
                ),
            ),
        ),
    )
    assert next_prompt_tokens(req, _SIMPLE_TOOLS, last_usage=500) > 500


def test_rollout_compaction_stays_lightweight_without_heavy_deps() -> None:
    harness_pkg = "_".join(("pydantic", "ai", "harness"))
    code = (
        "import json, sys; "
        "import rpent.planner.rollout.compaction; "
        f"forbidden = ('rpent.tools', 'openai', 'pydantic_ai', {harness_pkg!r}, "
        "'PIL', 'numpy', 'imageio'); "
        "loaded = sorted(m for m in forbidden if m in sys.modules); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert json.loads(proc.stdout) == []


def test_force_compaction_limit_none_relaxes_images_past_tiny_thinking() -> None:
    img0 = _fake_png(128, 128, b"0")
    img1 = _fake_png(128, 128, b"1")
    img2 = _fake_png(128, 128, b"2")
    img3 = _fake_png(128, 128, b"3")
    req = RolloutRequest(
        system="Sys.",
        items=(
            RolloutItem(
                role="user",
                parts=(
                    TextPart("Start."),
                    ImagePart(data=img0, media_type="image/png"),
                ),
            ),
            RolloutItem(
                role="assistant",
                parts=(
                    ThinkingPart("ok"),
                    ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
                ),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c1", name="ping", content="r1"),
                    ImagePart(data=img1, media_type="image/png"),
                ),
            ),
            RolloutItem(
                role="assistant",
                parts=(ToolCallPart(call_id="c2", name="ping", arguments={"x": 2}),),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c2", name="ping", content="r2"),
                    ImagePart(data=img2, media_type="image/png"),
                ),
            ),
            RolloutItem(
                role="assistant",
                parts=(ToolCallPart(call_id="c3", name="ping", arguments={"x": 3}),),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c3", name="ping", content="r3"),
                    ImagePart(data=img3, media_type="image/png"),
                ),
            ),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=None,
        max_fraction=None,
        max_tokens=None,
        keep_recent_images=3,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    compacted = PrefixCompactionStrategy(cfg, tools=_SIMPLE_TOOLS).compact_request(
        req, force=True
    )
    assert compacted is not None
    kept_imgs = [img for item in compacted.items for img in item_images(item)]
    # Relaxing keep_recent_images (3 -> 2) drops img1 rather than stopping after
    # pruning only the tiny ThinkingPart.
    assert kept_imgs == [img0, img2, img3]


def test_force_compaction_with_underestimated_tokens_slides_when_prune_insufficient() -> (
    None
):
    img0 = _fake_png(64, 64, b"0")
    img1 = _fake_png(64, 64, b"1")
    img2 = _fake_png(64, 64, b"2")
    req = RolloutRequest(
        system="Sys.",
        items=(
            RolloutItem(
                role="user",
                parts=(
                    TextPart("Start."),
                    ImagePart(data=img0, media_type="image/png"),
                ),
            ),
            RolloutItem(
                role="assistant",
                parts=(
                    ThinkingPart("tiny"),
                    ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
                ),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c1", name="ping", content="x" * 200),
                    ImagePart(data=img1, media_type="image/png"),
                ),
            ),
            RolloutItem(
                role="assistant",
                parts=(ToolCallPart(call_id="c2", name="ping", arguments={"x": 2}),),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c2", name="ping", content="y" * 200),
                    ImagePart(data=img2, media_type="image/png"),
                ),
            ),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=None,
        max_fraction=None,
        max_tokens=100,
        keep_recent_images=2,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    # current_tokens far exceeds limit so pruning images alone cannot satisfy
    # current_tokens - saved <= limit.
    compacted = PrefixCompactionStrategy(cfg, tools=_SIMPLE_TOOLS).compact_request(
        req, current_tokens=50_000, force=True
    )
    assert compacted is not None
    assert len(compacted.items) < len(req.items)
    assert compacted.items[0].role == "user"
    assert compacted.items[-1].role == "tool"


@pytest.mark.parametrize("with_single_non_opening_image", [False, True])
def test_force_compaction_limit_none_returns_thinking_prune_when_images_cannot_relax(
    with_single_non_opening_image: bool,
) -> None:
    tool_parts: tuple[ToolResultPart | ImagePart, ...] = (
        (
            ToolResultPart(call_id="c1", name="ping", content="r1"),
            ImagePart(data=_fake_png(64, 64, b"1"), media_type="image/png"),
        )
        if with_single_non_opening_image
        else (ToolResultPart(call_id="c1", name="ping", content="r1"),)
    )
    req = RolloutRequest(
        system="Sys.",
        items=(
            RolloutItem(role="user", parts=(TextPart("Start."),)),
            RolloutItem(
                role="assistant",
                parts=(
                    ThinkingPart("verbose reasoning " * 100),
                    ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
                ),
            ),
            RolloutItem(role="tool", parts=tool_parts),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=1,
        context_window=None,
        max_fraction=None,
        max_tokens=None,
        keep_recent_images=1,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    compacted = PrefixCompactionStrategy(cfg, tools=_SIMPLE_TOOLS).compact_request(
        req, force=True
    )
    assert compacted is not None
    # ThinkingPart pruned; must NOT fall through to sliding-window message deletion.
    assert len(compacted.items) == len(req.items)
    assert not any(
        isinstance(part, ThinkingPart)
        for item in compacted.items
        for part in item.parts
    )


def test_force_compaction_overflow_with_current_tokens_none_relaxes_images() -> None:
    img0 = _fake_png(64, 64, b"0")
    img1 = _fake_png(64, 64, b"1")
    img2 = _fake_png(64, 64, b"2")
    req = RolloutRequest(
        system="Sys.",
        items=(
            RolloutItem(
                role="user",
                parts=(
                    TextPart("Start."),
                    ImagePart(data=img0, media_type="image/png"),
                ),
            ),
            RolloutItem(
                role="assistant",
                parts=(
                    ThinkingPart("short thought"),
                    ToolCallPart(call_id="c1", name="ping", arguments={"x": 1}),
                ),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c1", name="ping", content="ok1"),
                    ImagePart(data=img1, media_type="image/png"),
                ),
            ),
            RolloutItem(
                role="assistant",
                parts=(ToolCallPart(call_id="c2", name="ping", arguments={"x": 2}),),
            ),
            RolloutItem(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c2", name="ping", content="ok2"),
                    ImagePart(data=img2, media_type="image/png"),
                ),
            ),
        ),
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=None,
        max_fraction=None,
        # Local estimate is well below limit, mimicking HTTP 400 server overflow.
        max_tokens=100_000,
        keep_recent_images=2,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    compacted = PrefixCompactionStrategy(cfg, tools=_SIMPLE_TOOLS).compact_request(
        req, current_tokens=None, force=True
    )
    assert compacted is not None
    kept_imgs = [img for item in compacted.items for img in item_images(item)]
    # Must NOT return after only pruning ThinkingPart; relax keep_recent_images
    # to 1 instead.
    assert kept_imgs == [img0, img2]
