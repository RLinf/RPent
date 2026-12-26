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
from collections.abc import Iterable
from typing import Any

import pytest
from openai_codex.generated.v2_all import ResponseItem

from rpent.planner.context import (
    ImagePart,
    Item,
    Request,
    ResponsesPayload,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    item_to_response_items,
    request_to_responses_payload,
)

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)
_TINY_JPEG = b"\xff\xd8\xff\xe0payload"


def _validate_all(items: Iterable[dict[str, Any]]) -> None:
    for item in items:
        ResponseItem.model_validate(item)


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
    _validate_all(payload.injected_items)

    assert payload.base_instructions == "SYS"
    assert payload.final_user_item == final_user

    expected_b64 = base64.b64encode(_TINY_PNG).decode("ascii")
    expected_uri = f"data:image/png;base64,{expected_b64}"

    assert len(payload.injected_items) == 5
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
    assert payload.injected_items[1] == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Running cell 1."}],
    }
    fn_call = payload.injected_items[2]
    assert fn_call["type"] == "function_call"
    assert fn_call["call_id"] == "call_1"
    assert fn_call["name"] == "python"
    assert json.loads(fn_call["arguments"]) == {"code": "x = 1\n"}
    fn_out = payload.injected_items[3]
    assert fn_out["type"] == "function_call_output"
    assert fn_out["call_id"] == "call_1"
    assert json.loads(fn_out["output"]) == {
        "accepted": True,
        "cell_id": "cell_000001",
    }
    assert payload.injected_items[4] == {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "[wrist_cam]"},
            {"type": "input_image", "image_url": expected_uri},
        ],
    }


def test_natural_order_interleaved_thinking_text_and_tool_call() -> None:
    item = Item(
        role="assistant",
        parts=(
            ThinkingPart(
                text="first thought",
                id="rs_custom_1",
                signature="enc_1",
                provider_name="openai",
            ),
            TextPart("mid text"),
            ThinkingPart(
                text="second thought",
                id="non_rs_id",
                signature="enc_2",
                provider_name="codex",
            ),
            ToolCallPart(
                call_id="c1",
                name="move_arm",
                arguments={"z": 1, "a": 2},
                raw_arguments='{"z": 1,  "a": 2}',
            ),
        ),
    )

    emitted = item_to_response_items(
        item,
        tool_name_fn=lambda name: f"mcp__rpent__{name}",
    )
    _validate_all(emitted)

    assert [entry["type"] for entry in emitted] == [
        "reasoning",
        "message",
        "reasoning",
        "function_call",
    ]
    assert emitted[0] == {
        "type": "reasoning",
        "id": "rs_custom_1",
        "summary": [{"type": "summary_text", "text": "first thought"}],
        "encrypted_content": "enc_1",
    }
    assert emitted[1] == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "mid text"}],
    }
    assert emitted[2] == {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "second thought"}],
        "encrypted_content": "enc_2",
    }
    assert emitted[3] == {
        "type": "function_call",
        "call_id": "c1",
        "name": "mcp__rpent__move_arm",
        "arguments": '{"z": 1,  "a": 2}',
    }


def test_cross_provider_thinking_guard_and_unique_ids_across_turns() -> None:
    req = Request(
        system="SYS",
        items=(
            Item(
                role="assistant",
                parts=(
                    # Foreign Anthropic signature-only item must be skipped.
                    ThinkingPart(
                        id="rs_anth_only",
                        signature="anth_sig_only",
                        provider_name="anthropic",
                    ),
                    # Foreign Anthropic thinking keeps summary, drops signature and rs_ id.
                    ThinkingPart(
                        id="rs_anth_text",
                        text="anth summary",
                        signature="anth_sig_text",
                        provider_name="anthropic",
                    ),
                    # provider_name=None fails closed: drops signature and rs_ id.
                    ThinkingPart(
                        id="rs_none_only",
                        signature="none_sig_only",
                        provider_name=None,
                    ),
                    ThinkingPart(
                        id="rs_none_text",
                        text="unknown provider summary",
                        signature="none_sig_text",
                        provider_name=None,
                    ),
                    # Case-normalized openai-responses provider preserves signature & rs_ id.
                    ThinkingPart(
                        id="rs_oai_resp",
                        signature="openai_enc",
                        provider_name=" OpenAI-Responses ",
                    ),
                ),
            ),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(text="turn 2 thought", provider_name="codex"),
                    TextPart("done"),
                ),
            ),
        ),
    )

    payload = request_to_responses_payload(req)
    _validate_all(payload.injected_items)

    assert len(payload.injected_items) == 5
    r0, r1, r2, r3, msg = payload.injected_items
    assert r0 == {
        "type": "reasoning",
        "id": "rs_0",
        "summary": [{"type": "summary_text", "text": "anth summary"}],
    }
    assert "encrypted_content" not in r0
    assert r1 == {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "unknown provider summary"}],
    }
    assert "encrypted_content" not in r1
    assert r2 == {
        "type": "reasoning",
        "id": "rs_oai_resp",
        "summary": [],
        "encrypted_content": "openai_enc",
    }
    assert r3 == {
        "type": "reasoning",
        "id": "rs_3",
        "summary": [{"type": "summary_text", "text": "turn 2 thought"}],
    }
    assert len({r0["id"], r1["id"], r2["id"], r3["id"]}) == 4
    assert msg == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "done"}],
    }


def test_tool_error_prefix_and_image_mime_inference() -> None:
    req = Request(
        system="SYS",
        items=(
            Item(
                role="user",
                parts=(ImagePart(data=_TINY_JPEG, media_type="", label="cam"),),
            ),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(call_id="c1", name="python", arguments={}),
                    ToolCallPart(call_id="c2", name="python", arguments={}),
                    ToolCallPart(call_id="c3", name="python", arguments={}),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id="c1", name="python", content="boom", is_error=True
                    ),
                    ToolResultPart(
                        call_id="c2", name="python", content=None, is_error=True
                    ),
                    ToolResultPart(
                        call_id="c3",
                        name="python",
                        content="Error: already prefixed",
                        is_error=True,
                    ),
                ),
            ),
        ),
    )

    payload = request_to_responses_payload(req)
    _validate_all(payload.injected_items)
    expected_jpeg_b64 = base64.b64encode(_TINY_JPEG).decode("ascii")
    assert payload.injected_items[0]["content"][1]["image_url"] == (
        f"data:image/jpeg;base64,{expected_jpeg_b64}"
    )
    assert payload.injected_items[4]["output"] == "Error: boom"
    assert payload.injected_items[5]["output"] == "Error"
    assert payload.injected_items[6]["output"] == "Error: already prefixed"

    raw_payload = request_to_responses_payload(req, prefix_tool_error=False)
    _validate_all(raw_payload.injected_items)
    assert raw_payload.injected_items[4]["output"] == "boom"
    assert raw_payload.injected_items[5]["output"] == ""
    assert raw_payload.injected_items[6]["output"] == "Error: already prefixed"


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
    _validate_all(payload.injected_items)
    assert payload.final_user_item is None
    assert len(payload.injected_items) == 2
    assert payload.injected_items[0]["type"] == "function_call"
    assert payload.injected_items[1] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "ok",
    }


def test_include_images_false_omits_images_and_falls_back_when_all_omitted() -> None:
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
            Item(
                role="user",
                parts=(ImagePart(data=_TINY_PNG, label="only_img"),),
            ),
            Item(role="user", parts=(TextPart("Next"),)),
        ),
    )

    payload = request_to_responses_payload(req, include_images=False)
    _validate_all(payload.injected_items)
    assert payload.injected_items == (
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Look"}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "[images omitted]"}],
        },
    )


def test_item_to_response_items_rejects_unsupported_roles_and_parts() -> None:
    with pytest.raises(ValueError, match="Unsupported item role"):
        item_to_response_items(Item(role="system", parts=(TextPart("sys"),)))  # type: ignore[arg-type]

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
    _validate_all(payload.injected_items)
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


def test_duplicate_rs_reasoning_ids_rewrite_and_strip_encrypted_content() -> None:
    req = Request(
        system="SYS",
        items=(
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(
                        text="turn 1",
                        id="rs_1",
                        signature="enc_1",
                        provider_name="codex",
                    ),
                ),
            ),
            Item(
                role="assistant",
                parts=(ThinkingPart(text="turn 2", id=None, provider_name="codex"),),
            ),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(
                        text="turn 3",
                        id="rs_1",
                        signature="enc_dup_with_text",
                        provider_name="codex",
                    ),
                ),
            ),
            Item(
                role="assistant",
                parts=(
                    # Duplicate rs_ ID with no text/content is skipped after stripping signature.
                    ThinkingPart(
                        text="",
                        id="rs_1",
                        signature="enc_dup_only",
                        provider_name="codex",
                    ),
                ),
            ),
        ),
    )

    payload = request_to_responses_payload(req)
    _validate_all(payload.injected_items)
    assert len(payload.injected_items) == 3
    ids = [item["id"] for item in payload.injected_items]
    assert len(set(ids)) == 3
    assert all(rid.startswith("rs_") for rid in ids)
    assert payload.injected_items[0]["encrypted_content"] == "enc_1"
    assert "encrypted_content" not in payload.injected_items[2]


def test_provider_details_summary_and_raw_content_roundtrip() -> None:
    req = Request(
        system="SYS",
        items=(
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(
                        text="sum A\nsum B\nraw 1\nraw 2",
                        id="rs_multi",
                        signature="enc_multi",
                        provider_name="codex",
                        provider_details={
                            "summary": ("sum A", "sum B"),
                            "raw_content": ("raw 1", "raw 2"),
                        },
                    ),
                ),
            ),
        ),
    )
    payload = request_to_responses_payload(req)
    _validate_all(payload.injected_items)
    assert payload.injected_items == (
        {
            "type": "reasoning",
            "id": "rs_multi",
            "summary": [
                {"type": "summary_text", "text": "sum A"},
                {"type": "summary_text", "text": "sum B"},
            ],
            "content": [
                {"type": "reasoning_text", "text": "raw 1"},
                {"type": "reasoning_text", "text": "raw 2"},
            ],
            "encrypted_content": "enc_multi",
        },
    )


def test_empty_text_only_user_item_does_not_emit_images_omitted() -> None:
    req = Request(
        system="",
        items=(
            Item(role="user", parts=(TextPart(""),)),
            Item(role="user", parts=(TextPart("Keep me"),)),
        ),
    )
    payload = request_to_responses_payload(req, include_images=False)
    _validate_all(payload.injected_items)
    assert payload.injected_items == ()


def test_thread_inject_items_params_and_response_schema_contract() -> None:
    from openai_codex.generated.v2_all import (
        ThreadInjectItemsParams,
        ThreadInjectItemsResponse,
    )

    req = Request(
        system="SYS",
        items=(
            Item(role="user", parts=(TextPart("Step 1"),)),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(
                        text="plan",
                        id="rs_1",
                        signature="enc_1",
                        provider_name="openai",
                    ),
                    ToolCallPart(
                        call_id="c1", name="python", arguments={"code": "x=1"}
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(ToolResultPart(call_id="c1", name="python", content="ok"),),
            ),
            Item(role="user", parts=(TextPart("Step 2"),)),
        ),
    )
    payload = request_to_responses_payload(req)
    validated = ThreadInjectItemsParams.model_validate(
        {"threadId": "thread-1", "items": list(payload.injected_items)}
    )
    assert validated.thread_id == "thread-1"
    assert len(validated.items) == len(payload.injected_items)
    item1 = validated.items[1]
    assert (
        item1["encrypted_content"]
        if isinstance(item1, dict)
        else item1.root.encrypted_content
    ) == "enc_1"
    resp = ThreadInjectItemsResponse.model_validate({})
    assert resp is not None
