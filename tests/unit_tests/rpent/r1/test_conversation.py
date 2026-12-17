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
import subprocess
import sys

import pytest
from PIL import Image

from rpent.r1.compaction import R1_CONTEXT, next_prompt_tokens
from rpent.r1.conversation import CompactionConfig, EpisodeConversation
from rpent.r1.messages import template_message


def test_trainer_imports_without_the_model_or_simulator():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from rpent.r1.client import EpisodeClient
from rpent.r1.episode import Episode
extras = {"openai", "pydantic_ai", "torch", "fastapi", "mujoco", "robots"}
assert extras.isdisjoint(sys.modules), extras.intersection(sys.modules)
""",
        ],
        check=True,
    )


def test_no_tool_calls_do_not_use_the_validation_retry():
    conv = conversation()
    assert conv.validate_batch([]) == (None, [])
    assert conv.validate_or_retry_batch([]) == (None, None, None, False)
    assert conv.output_retries == 0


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


def test_readonly_validation_resets_retry_budget_after_a_valid_turn():
    conv = conversation(max_parallel_read_calls=2)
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
    assert (kind, args, retry) == ("tool_parallel_violation", None, True)
    assert conv.validate_or_retry_batch([bad, segment])[-1] is False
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
        conversation(enforce_seen_views=True).validate_or_retry_batch(
            [{"name": name, "arguments": args}]
        )[0]
        == error
    )


def test_compaction_releases_dropped_frames_and_their_encoded_images():
    conv = conversation(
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
        assert "data:image/png;base64," in str(conv.wire_messages(inline_base64=True))
        assert "base64" not in str(conv.wire_messages())
    assert conv.images() == [png(0), png(4), png(5)]
    assert set(conv._openai_wire_cache) == {id(m) for m in conv.messages if m.images}


def test_session_accepts_only_the_online_history_mode():
    assert (
        conversation(record_history=False).wire_messages()
        == conversation().wire_messages()
    )
    with pytest.raises(ValueError, match="record_history=False"):
        conversation(record_history=True)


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
    assert conv.images() == [png0, pngs[-2], pngs[-1]]


def test_template_decodes_arguments_without_changing_the_wire_request():
    conv = conversation()
    conv.append_assistant(
        tool_calls=[
            {
                "id": "tool",
                "function": {"name": "view_env", "arguments": '{"camera":"top"}'},
            }
        ]
    )
    raw = conv.wire_messages()[-1]
    assert template_message(raw)["tool_calls"][0]["function"]["arguments"] == {
        "camera": "top"
    }
    assert raw["tool_calls"][0]["function"]["arguments"] == '{"camera":"top"}'


@pytest.mark.parametrize("tokens, expected", [(48000, 6), (48001, 2), (62000, 2)])
def test_r1_usage_boundary_and_paired_fallback(tokens, expected):
    conv = conversation()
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
        str(i) for i in range(4 if tokens == 62000 else 1, 7)
    ]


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
    conv = conversation(enforce_seen_views=True)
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


@pytest.mark.parametrize("usage, first_kept", [(None, 3), (48_001, 0)])
def test_overflow_assumes_a_full_window_only_without_measured_usage(usage, first_kept):
    conv = conversation(compaction=R1_CONTEXT)
    for i in range(6):
        conv.append_assistant(content=str(i), reasoning_content="small cut")
        conv.append_retry_feedback("use a tool")
    assert not conv.maybe_compact()
    assert conv.maybe_compact(usage, force=True)
    assert [m["content"] for m in conv.wire_messages() if m["role"] == "assistant"] == [
        str(i) for i in range(first_kept, 6)
    ]


def test_consecutive_cuts_keep_only_the_visible_prefix_for_the_next_turn():
    conv = conversation(compaction=R1_CONTEXT)
    for i in range(6):
        conv.append_assistant(content=str(i), reasoning_content="x" * 1000)
        conv.append_retry_feedback("use a tool")
    assert conv.maybe_compact(48_001)
    assert conv.maybe_compact(65_536, force=True)
    prefix = conv.wire_messages()
    conv.append_assistant(content="last turn")
    assert conv.wire_messages() == [
        *prefix,
        {"role": "assistant", "content": "last turn"},
    ]


def test_single_tool_mode_leaves_view_and_mask_lookup_to_the_environment():
    conv = conversation()
    point = {"name": "segment", "arguments": {"point": [1, 2], "camera": "front"}}
    mask = {"name": "back_project", "arguments": {"mask_id": "missing"}}
    conv.known_mask_ids["other"] = (0, "top")
    assert conv.validate_batch([point])[0] is None
    assert conv.validate_batch([mask])[0] is None
    assert conv.validate_batch([point, point])[0] == "tool_parallel_violation"
    assert (
        conversation(max_parallel_read_calls=2).validate_batch([mask])[0]
        == "tool_unknown_mask_id"
    )


def test_chat_payload_estimates_large_replies_without_usage():
    conv = conversation()
    for i in range(4):
        conv.append_assistant(reasoning_content=str(i) * 50_000)
    assert conv.estimate_tokens() > 48_000
    assert len([m for m in conv.wire_messages() if m.get("reasoning_content")]) == 4
    payload = conv.chat_payload()
    assert [
        m["reasoning_content"]
        for m in payload["messages"]
        if m.get("reasoning_content")
    ] == ["2" * 50_000, "3" * 50_000]
    assert conv.chat_payload() == payload


def test_empty_argument_hint_comes_from_the_tool_schema():
    conv = EpisodeConversation(
        system_prompt="system",
        user_message="task",
        initial_observation_text="{}",
        environment="arm",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "submit",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            }
        ],
    )
    error, feedback, _, retry = conv.validate_or_retry_batch(
        [{"name": "submit", "arguments": {"invalid": 1}}]
    )
    assert error == "tool_arguments" and retry
    assert "Call submit alone with empty arguments ({})." in feedback
