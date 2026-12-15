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
import json

import pytest
from PIL import Image

from rpent.r1.compaction import R1_CONTEXT, next_prompt_tokens
from rpent.r1.conversation import CompactionConfig, EpisodeConversation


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


def test_readonly_validation_and_cumulative_retry_budget():
    conv = conversation()
    segment = {"name": "segment", "arguments": {"camera": "top", "point": [5, 4]}}
    project = {"name": "back_project", "arguments": {"mask_id": "m"}}
    kind, _, args, retry = conv.validate_or_retry_batch([segment, project])
    assert (kind, args, retry) == ("tool_unknown_mask_id", None, True)
    assert not conv.known_mask_ids
    assert conv.validate_or_retry_batch([segment])[0] is None
    conv.append_tool_result(
        tool_name="segment",
        tool_call_id="s",
        text='{"mask_id":"m","camera":"top","step":0}',
    )
    assert conv.validate_or_retry_batch([segment, project])[2] == [
        segment["arguments"],
        project["arguments"],
    ]
    bad = {"name": "execute_actions", "arguments": {}}
    kind, _, args, retry = conv.validate_or_retry_batch([bad, segment])
    assert (kind, args, retry) == ("tool_parallel_violation", None, False)
    assert conv.output_retries == 2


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
        conversation().validate_or_retry_batch([{"name": name, "arguments": args}])[0]
        == error
    )


def test_training_disposes_old_images_offline_keeps_each_target_once():
    for record in (False, True):
        conv = conversation(
            record_history=record,
            compaction=CompactionConfig(max_messages=3, keep_messages=2),
        )
        for i in range(5):
            conv.maybe_compact()
            conv.append_assistant(
                tool_calls=[
                    {
                        "id": str(i),
                        "type": "function",
                        "function": {"name": "view_env", "arguments": "{}"},
                    }
                ]
            )
            conv.append_tool_result(
                tool_name="view_env",
                tool_call_id=str(i),
                text=json.dumps({"step": i}),
                images=[png(i + 1)],
            )
            assert "data:image/png;base64," in str(
                conv.wire_messages(inline_base64=True)
            )
            assert "base64" not in str(conv.wire_messages())
        assert len(conv.images()) == 3
        if record:
            assert [
                i for chain in conv.export_chains() for i in chain["turn_indices"]
            ] == list(range(5))
            assert len(conv.all_images_by_id()) == 6
            archive = conv.full_wire_messages(inline_base64=True)
            assert str(archive).count("data:image/png;base64,") == 6
            assert len(conv._openai_wire_cache) == 3
        else:
            assert not conv.full_messages
            assert len(conv.all_images_by_id()) == 3
            assert len(conv._openai_wire_cache) == 3


@pytest.mark.parametrize(
    "bad", [{"strategy": "auto"}, {"keep_messages": 0}, {"max_fraction": 1.5}]
)
def test_invalid_window(bad):
    with pytest.raises(ValueError):
        CompactionConfig(**bad)


def test_dynamic_compaction_and_fallback():
    png0 = png(10)
    pngs = [png(20 + i * 20) for i in range(6)]
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text='{"step": 0, "images": [{"camera": "agentview", "size": [512, 512]}]}',
        tools=[],
        environment="libero",
        initial_images=[png0],
        initial_image_cameras=["agentview"],
        compaction=CompactionConfig(
            strategy="dynamic",
            max_messages=None,
            max_tokens=1500,
            keep_messages=4,
            keep_recent_images=2,
            keep_recent_thinking=2,
            preserve_opening_images=True,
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

    old_wire_snapshot = [dict(m) for m in conv.wire_messages()]
    old_first_tool_user_msg = conv.messages[2].wire[1]
    assert conv.maybe_compact() is True

    # Old wire dicts must NOT have been mutated in place
    assert old_first_tool_user_msg["content"][2]["type"] == "image_url"
    assert len(old_wire_snapshot) > 0

    # All 1 + 12 logical messages preserved (no text dropped)
    assert len(conv.messages) == 13
    # Opening image + last 2 intermediate images preserved (3 total)
    assert conv.images() == [png0, pngs[-2], pngs[-1]]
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
    conv.compaction = CompactionConfig(
        strategy="dynamic",
        max_messages=None,
        max_tokens=10,
        keep_messages=4,
        keep_recent_images=2,
        keep_recent_thinking=2,
        preserve_opening_images=True,
    )
    assert conv.maybe_compact() is True
    assert len(conv.messages) <= 6
    assert conv.messages[0].kind == "opening"
    assert conv.messages[0].images == (png0,)
    # Lossless full_messages retains every turn and image across compaction events
    assert len(conv.full_messages) == 13
    assert len(conv.compaction_events) == 2
    assert len(conv.all_images_by_id()) == 7


def test_token_count_checks_template_placeholders_and_decodes_arguments():
    class Tokenizer:
        placeholder = "<|image_pad|>"

        def apply_chat_template(self, messages, **kwargs):
            assert messages[-1]["tool_calls"][0]["function"]["arguments"] == {
                "camera": "top"
            }
            return self.placeholder

        def __call__(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {"input_ids": [10, 12, 13]}

    conv = conversation()
    conv.append_assistant(
        tool_calls=[
            {
                "id": "tool",
                "function": {"name": "view_env", "arguments": '{"camera":"top"}'},
            }
        ]
    )
    tokenizer = Tokenizer()
    assert conv.prompt_tokens(tokenizer) == 3 + 256 - 1
    tokenizer.placeholder = ""
    with pytest.raises(ValueError, match="placeholder"):
        conv.prompt_tokens(tokenizer)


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
    assert len(conv.full_messages) == 13
    assert len(conv.all_images_by_id()) == 13


def test_window_keeps_the_call_that_owns_parallel_receipts():
    conv = conversation(
        compaction=CompactionConfig(
            strategy="dynamic", keep_messages=1, max_tokens=48_000
        )
    )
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


def test_window_keeps_the_owner_when_call_ids_restart_each_turn():
    conv = conversation(compaction=CompactionConfig(max_messages=6, keep_messages=3))
    for turn in range(3):
        conv.append_assistant(content=str(turn), tool_calls=[{"id": "same"}])
        conv.append_tool_result(tool_name="segment", tool_call_id="same", text="{}")
    assert conv.maybe_compact()
    assert [m.kind for m in conv.messages] == [
        "opening",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert conv.messages[1].wire[0]["content"] == "1"


def test_two_compactions_between_turns_do_not_duplicate_training_targets():
    conv = conversation(compaction=R1_CONTEXT)
    for i in range(6):
        conv.append_assistant(content=str(i), reasoning_content="x" * 1000)
        conv.append_retry_feedback("use a tool")
    assert conv.maybe_compact(48_001)
    assert conv.maybe_compact(65_536, force=True)
    assert len(conv.export_chains()) == 1
    prefix = conv.wire_messages()
    conv.append_assistant(content="last turn")
    first, last = conv.export_chains()
    assert first["turn_indices"] == list(range(6))
    assert first["compaction_triggered_after"]
    assert last["turn_indices"] == [6]
    assert last["compaction_event_index"] == 1
    assert last["messages"][: last["prefix_wire_count"]] == prefix
    assert last["messages"][last["prefix_wire_count"] :] == [
        {"role": "assistant", "content": "last turn"}
    ]
