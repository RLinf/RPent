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

"""Unit tests for the neutral ``Request`` -> Codex Responses adapter."""

from __future__ import annotations

import base64
import json

import pytest

from rpent.planner.context import (
    ImagePart,
    Item,
    Request,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from rpent.planner.context.adapters import (
    ResponsesPayload,
    item_to_response_items,
    request_to_responses_payload,
)

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_single_user_item_splits_with_empty_injected_items() -> None:
    user_item = Item(role="user", parts=(TextPart("Solve task"),))
    req = Request(system="SYS_PROMPT", items=(user_item,))

    payload = request_to_responses_payload(req)

    assert isinstance(payload, ResponsesPayload)
    assert payload.base_instructions == "SYS_PROMPT"
    assert payload.injected_items == ()
    assert payload.final_user_item == user_item


def test_multi_turn_history_converts_user_assistant_tool_and_labeled_image() -> None:
    final_user = Item(role="user", parts=(TextPart("Now finish."),))
    req = Request(
        system="SYS",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("Inspect view."),
                    ImagePart(data=_TINY_PNG, label="front_cam"),
                ),
            ),
            Item(
                role="assistant",
                parts=(
                    TextPart("Running cell 1."),
                    ToolCallPart(
                        call_id="call_1",
                        name="python",
                        arguments={"code": "x = 1\n"},
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id="call_1",
                        name="python",
                        content={"accepted": True, "cell_id": "cell_000001"},
                    ),
                    ImagePart(data=_TINY_PNG, label="wrist_cam"),
                ),
            ),
            final_user,
        ),
    )

    payload = request_to_responses_payload(req)

    assert payload.base_instructions == "SYS"
    assert payload.final_user_item == final_user

    expected_b64 = base64.b64encode(_TINY_PNG).decode("ascii")
    expected_uri = f"data:image/png;base64,{expected_b64}"

    assert len(payload.injected_items) == 5

    # 1. History user message with text + labeled image_url
    user_msg = payload.injected_items[0]
    assert user_msg == {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Inspect view."},
            {"type": "input_text", "text": "[front_cam]"},
            {"type": "input_image", "image_url": expected_uri},
        ],
    }
    assert "url" not in user_msg["content"][2]

    # 2. Assistant output_text message
    assert payload.injected_items[1] == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Running cell 1."}],
    }

    # 3. Assistant function_call
    fn_call = payload.injected_items[2]
    assert fn_call["type"] == "function_call"
    assert fn_call["call_id"] == "call_1"
    assert fn_call["name"] == "python"
    assert json.loads(fn_call["arguments"]) == {"code": "x = 1\n"}

    # 4. Tool function_call_output
    fn_out = payload.injected_items[3]
    assert fn_out["type"] == "function_call_output"
    assert fn_out["call_id"] == "call_1"
    assert json.loads(fn_out["output"]) == {
        "accepted": True,
        "cell_id": "cell_000001",
    }

    # 5. Trailing user message carrying tool-attached image
    assert payload.injected_items[4] == {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "[wrist_cam]"},
            {"type": "input_image", "image_url": expected_uri},
        ],
    }


def test_trailing_tool_item_leaves_final_user_item_none() -> None:
    req = Request(
        system="SYS",
        items=(
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        call_id="call_1",
                        name="python",
                        arguments={"code": "y = 2"},
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id="call_1",
                        name="python",
                        content="ok",
                    ),
                ),
            ),
        ),
    )

    payload = request_to_responses_payload(req)
    assert payload.final_user_item is None
    assert len(payload.injected_items) == 2
    assert payload.injected_items[0]["type"] == "function_call"
    assert payload.injected_items[1] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "ok",
    }


def test_include_images_false_omits_images_and_labels() -> None:
    req = Request(
        system="",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("Look"),
                    ImagePart(data=_TINY_PNG, label="cam"),
                ),
            ),
            Item(role="user", parts=(TextPart("Next"),)),
        ),
    )

    payload = request_to_responses_payload(req, include_images=False)
    assert payload.injected_items == (
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Look"}],
        },
    )


def test_item_to_response_items_rejects_unsupported_roles_and_parts() -> None:
    with pytest.raises(ValueError, match="Unsupported item role"):
        item_to_response_items(Item(role="system", parts=(TextPart("sys"),)))

    with pytest.raises(TypeError, match="Unsupported part ToolCallPart in user item"):
        item_to_response_items(
            Item(
                role="user",
                parts=(ToolCallPart(call_id="c1", name="python", arguments={}),),
            )
        )

    with pytest.raises(TypeError, match="Unsupported part ImagePart in assistant item"):
        item_to_response_items(
            Item(role="assistant", parts=(ImagePart(data=_TINY_PNG),))
        )

    with pytest.raises(TypeError, match="Unsupported part ToolCallPart in tool item"):
        item_to_response_items(
            Item(
                role="tool",
                parts=(ToolCallPart(call_id="c1", name="python", arguments={}),),
            )
        )


def test_responses_payload_groups_consecutive_tool_items_before_user_message() -> None:
    req = Request(
        system="SYS",
        items=(
            Item(role="user", parts=(TextPart("GO"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        call_id="c1", name="python", arguments={"code": "a=1"}
                    ),
                    ToolCallPart(
                        call_id="c2", name="python", arguments={"code": "b=2"}
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c1", name="python", content="r1"),
                    TextPart("note1"),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c2", name="python", content="r2"),
                    TextPart("note2"),
                ),
            ),
        ),
    )

    payload = request_to_responses_payload(req)
    assert [item["type"] for item in payload.injected_items] == [
        "message",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
        "message",
    ]
    assert payload.injected_items[3]["call_id"] == "c1"
    assert payload.injected_items[4]["call_id"] == "c2"
    assert payload.injected_items[5] == {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "note1"},
            {"type": "input_text", "text": "note2"},
        ],
    }
