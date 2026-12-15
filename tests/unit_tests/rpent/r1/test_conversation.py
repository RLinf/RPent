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


"""Tool causality, image history and compaction boundaries for R1."""

import io

import pytest
from PIL import Image

from rpent.r1.compaction import R1_CONTEXT, R1Context, next_prompt_tokens
from rpent.r1.conversation import EpisodeConversation


def png(pixel):
    buffer = io.BytesIO()
    Image.new("RGB", (512, 512), (pixel, pixel, pixel)).save(buffer, "PNG")
    return buffer.getvalue()


def conversation(**options):
    return EpisodeConversation.from_session(
        {
            "system_prompt": "system",
            "user_message": "task",
            "initial_observation": '{"step":0,"images":[{"camera":"top"}]}',
            "image_cameras": ["top"],
            "environment": "libero",
            "tools": [
                {
                    "type": "function",
                    "function": {"name": name, "parameters": {"type": "object"}},
                }
                for name in ["segment", "back_project", "view_env", "execute_actions"]
            ],
        },
        [png(0)],
        **options,
    )


def test_batch_uses_only_masks_from_previous_turns():
    conv = conversation()
    segment = {"name": "segment", "arguments": {"camera": "top", "point": [5, 4]}}
    project = {"name": "back_project", "arguments": {"mask_id": "m"}}
    kind, args = conv.validate_batch([segment, project])
    assert (kind, args) == ("tool_unknown_mask_id", [])
    assert not conv.known_mask_ids
    assert conv.validate_batch([segment])[0] is None
    conv.append_tool_result(
        tool_name="segment",
        tool_call_id="s",
        text='{"mask_id":"m","camera":"top","step":0}',
    )
    assert conv.validate_batch([segment, project])[1] == [
        segment["arguments"],
        project["arguments"],
    ]
    bad = {"name": "execute_actions", "arguments": {}}
    kind, args = conv.validate_batch([bad, segment])
    assert (kind, args) == ("tool_parallel_violation", [])


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("back_project", {"box": [1, 2, 0, 4]}, "tool_arguments"),
        ("back_project", {"z_range_cm": [1, 0]}, "tool_arguments"),
        ("segment", {"point": [4, 5], "camera": "front"}, "tool_unseen_view"),
        ("segment", '{"point":[1,NaN]}', "tool_arguments"),
        ("execute_actions", "null", "tool_arguments"),
        ("unknown", {}, "tool_name"),
    ],
)
def test_tool_errors(name, args, error):
    assert (
        conversation().validate_batch([{"name": name, "arguments": args}])[0] == error
    )


@pytest.mark.parametrize(
    "bad", [{"max_tokens": 70_000}, {"keep_messages": 0}, {"keep_recent_images": -1}]
)
def test_invalid_window(bad):
    with pytest.raises(ValueError):
        R1Context(**bad)


def test_dynamic_compaction_and_fallback():
    png0 = png(10)
    pngs = [png(20 + i * 20) for i in range(6)]
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text='{"step": 0, "images": [{"camera": "agentview", "size": [512, 512]}]}',
        tools=conversation().tools,
        environment="libero",
        initial_images=[png0],
        initial_image_cameras=["agentview"],
        compaction=R1Context(
            max_tokens=1500,
            keep_messages=4,
            keep_recent_images=2,
            keep_recent_thinking=2,
        ),
    )
    # Opening message carries step=0 image
    assert conv.images() == [png0]
    assert '<observation step="0" camera="agentview"' in str(conv.wire_messages()[1])

    for i, img in enumerate(pngs):
        cid = f"call_{i}"
        conv.append_assistant(
            content=None,
            reasoning_content=f"long reasoning step {i} " + ("x" * 200),
            tool_calls=[
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "view_env", "arguments": "{}"},
                }
            ],
        )
        conv.append_tool_result(
            tool_name="view_env",
            tool_call_id=cid,
            text=f'{{"step": {i + 1}}}',
            images=[img],
        )

    conv.wire_messages(inline_base64=True)
    assert len(conv._openai_wire_cache) == 7
    old_wire_snapshot = [dict(m) for m in conv.wire_messages()]
    old_first_tool_user_msg = conv.messages[2].wire[1]
    assert conv.maybe_compact() is True

    assert old_first_tool_user_msg["content"][2]["type"] == "image_url"
    assert old_wire_snapshot[2].get("reasoning_content")

    # All 1 + 12 logical messages preserved (no text dropped)
    assert len(conv.messages) == 13
    # Opening image + last 2 intermediate images preserved (3 total)
    assert conv.images() == [png0, pngs[-2], pngs[-1]]
    assert len(conv._openai_wire_cache) == 3
    image_url_parts = [
        part
        for msg in conv.wire_messages()
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if part.get("type") == "image_url"
    ]
    assert len(image_url_parts) == len(conv.images()) == 3

    # Older intermediate images replaced with [image omitted]
    omitted_count = sum(
        1
        for msg in conv.wire_messages()
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if part == {"type": "text", "text": "[image omitted]"}
    )
    assert omitted_count == 4

    # Only last 2 assistant messages retain reasoning_content
    assistants = [m for m in conv.messages if m.kind == "assistant"]
    assert all("reasoning_content" not in m.wire[0] for m in assistants[:-2])
    assert all("reasoning_content" in m.wire[0] for m in assistants[-2:])

    # Extreme pure-text overflow triggers base fallback cleanly (no infinite loop)
    conv.compaction = R1Context(
        max_tokens=10,
        keep_messages=4,
        keep_recent_images=2,
        keep_recent_thinking=2,
    )
    assert conv.maybe_compact() is True
    assert len(conv.messages) <= 6
    assert conv.messages[0].kind == "opening"
    assert conv.messages[0].images == (png0,)


@pytest.mark.parametrize("tokens, expected", [(48000, 6), (48001, 4), (62000, 4)])
def test_r1_usage_boundary_and_paired_fallback(tokens, expected):
    conv = conversation(compaction=R1_CONTEXT)
    for i in range(1, 7):
        conv.append_assistant(
            content=None,
            reasoning_content=f"thought {i}",
            tool_calls=[
                {
                    "id": str(i),
                    "type": "function",
                    "function": {"name": "view_env", "arguments": "{}"},
                }
            ],
        )
        previous = conv.estimate_tokens()
        conv.append_tool_result(
            tool_name="view_env",
            tool_call_id=str(i),
            text="{}",
            images=[png(i), png(i + 10)],
        )
    last_usage = tokens - (conv.estimate_tokens() - previous)
    budget = next_prompt_tokens(conv.messages, conv.tools, last_usage)
    assert budget == tokens
    assert conv.maybe_compact(budget) == (tokens > 48000)
    assert conv.images() == [png(0)] + [
        png(pixel) for i in range(7 - expected, 7) for pixel in (i, i + 10)
    ]
    assert [
        m["reasoning_content"]
        for m in conv.wire_messages()
        if m.get("reasoning_content")
    ] == [f"thought {i}" for i in range(7 - expected, 7)]
    assert [c["id"] for m in conv.wire_messages() for c in m.get("tool_calls", [])] == [
        str(i) for i in range(2 if tokens == 62000 else 1, 7)
    ]


def test_window_keeps_the_call_that_owns_parallel_receipts():
    conv = conversation(compaction=R1Context(keep_messages=1))
    for i in range(2):
        ids = [f"{i}-a", f"{i}-b"]
        conv.append_assistant(tool_calls=[{"id": cid} for cid in ids])
        for cid in ids:
            conv.append_tool_result(tool_name="segment", tool_call_id=cid, text="{}")
    assert conv.maybe_compact(60_000)
    assert [msg.kind for msg in conv.messages] == [
        "opening",
        "assistant",
        "tool",
        "tool",
    ]
    assert conv.messages[1].tool_call_ids == ("1-a", "1-b")


def test_an_action_updates_the_visible_step_before_the_next_measurement():
    conv = conversation()
    conv.append_tool_result(
        tool_name="execute_actions",
        tool_call_id="step",
        text='{"final_state":{"step":3},"observation":{"images":[{"camera":"front"},{"camera":"reference"}]}}',
    )
    assert conv.latest_step == 3
    for camera, expected in [
        ("front", None),
        ("top", "tool_unseen_view"),
        ("reference", "tool_unseen_view"),
    ]:
        call = {"name": "segment", "arguments": {"camera": camera, "point": [1, 2]}}
        assert conv.validate_batch([call])[0] == expected
