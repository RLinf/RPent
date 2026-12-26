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

"""Unit tests for neutral Request adapters (Pydantic AI, OpenAI, and Codex)."""

from __future__ import annotations

import json

import numpy as np
from pydantic_ai.messages import (
    BinaryContent,
    CachePoint,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import TextPart as PydanticTextPart
from pydantic_ai.messages import ThinkingPart as PydanticThinkingPart
from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart

from rpent.planner.context.adapters import (
    request_to_openai_messages,
    request_to_pydantic_ai,
)
from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
)
from rpent.planner.stateless.model_backends.codex import _flatten_request_to_turn_input

_PNG = b"\x89PNG\r\n\x1a\nimg"


def test_single_user_item_with_cache_boundary_and_images() -> None:
    req = Request(
        system="sys prompt",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("static prefix", cache_boundary=True),
                    TextPart("dynamic suffix"),
                    ImagePart(data=_PNG, label="wrist"),
                ),
            ),
        ),
    )
    user_prompt, history = request_to_pydantic_ai(req, include_images=True)
    assert len(history) == 1
    assert isinstance(history[0], ModelRequest)
    assert isinstance(history[0].parts[0], SystemPromptPart)
    assert history[0].parts[0].content == "sys prompt"

    assert isinstance(user_prompt, list)
    assert user_prompt[0] == "static prefix"
    assert isinstance(user_prompt[1], CachePoint)
    assert user_prompt[2] == "dynamic suffix"
    assert user_prompt[3] == "[Image: wrist]"
    assert isinstance(user_prompt[4], BinaryContent)
    assert user_prompt[4].data == _PNG


def test_include_images_false_omits_binary_content() -> None:
    req = Request(
        system="",
        items=(Item(role="user", parts=(ImagePart(data=_PNG, label="cam"),)),),
    )
    user_prompt, history = request_to_pydantic_ai(req, include_images=False)
    assert history == []
    assert user_prompt == "[images omitted]"


def test_multi_turn_converts_user_and_assistant_items() -> None:
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("turn 1"),)),
            Item(role="assistant", parts=(TextPart("noted"),)),
            Item(role="user", parts=(TextPart("turn 2"),)),
        ),
    )
    user_prompt, history = request_to_pydantic_ai(req)
    assert user_prompt == "turn 2"
    assert len(history) == 3  # system, user, assistant
    assert isinstance(history[1], ModelRequest)
    assert isinstance(history[1].parts[0], UserPromptPart)
    assert isinstance(history[2], ModelResponse)


def test_pydantic_ai_adapter_converts_thinking_and_coalesced_tool_results() -> None:
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("inspect scene"),)),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart("Check two cameras."),
                    TextPart("Calling tools."),
                    ToolCallPart("c1", "view_env", {"camera": "top"}),
                    ToolCallPart("c2", "segment", {"point": [1, 2]}),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart("c1", "view_env", {"step": 1}),
                    ImagePart(data=_PNG, label="top"),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart("c2", "segment", "invalid point", is_error=True),
                ),
            ),
        ),
    )
    user_prompt, history = request_to_pydantic_ai(req, include_images=True)
    assert user_prompt is None
    assert len(history) == 4  # system, user, assistant, coalesced tool request

    assistant = history[2]
    assert isinstance(assistant, ModelResponse)
    assert isinstance(assistant.parts[0], PydanticThinkingPart)
    assert assistant.parts[0].content == "Check two cameras."
    assert isinstance(assistant.parts[1], PydanticTextPart)
    assert isinstance(assistant.parts[2], PydanticToolCallPart)
    assert assistant.parts[2].tool_call_id == "c1"
    assert assistant.parts[2].args == {"camera": "top"}
    assert isinstance(assistant.parts[3], PydanticToolCallPart)
    assert assistant.parts[3].tool_call_id == "c2"

    tool_req = history[3]
    assert isinstance(tool_req, ModelRequest)
    assert isinstance(tool_req.parts[0], ToolReturnPart)
    assert tool_req.parts[0].tool_call_id == "c1"
    assert tool_req.parts[0].content == {"step": 1}
    assert isinstance(tool_req.parts[1], RetryPromptPart)
    assert tool_req.parts[1].tool_call_id == "c2"
    assert tool_req.parts[1].content == "invalid point"
    assert isinstance(tool_req.parts[2], UserPromptPart)
    assert isinstance(tool_req.parts[2].content, list)
    assert tool_req.parts[2].content[0] == "[Image: top]"
    assert isinstance(tool_req.parts[2].content[1], BinaryContent)

    user_prompt_no_img, history_no_img = request_to_pydantic_ai(
        req, include_images=False
    )
    assert user_prompt_no_img is None
    assert len(history_no_img[3].parts) == 2


def test_pydantic_ai_adapter_sanitizes_tool_payloads_and_flushes_mid_loop() -> None:
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("inspect"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        "c1",
                        "segment",
                        {
                            "point": np.array([1.0, 2.0]),
                            "score": float("nan"),
                            "tags": {2, 1},
                        },
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        "c1",
                        "segment",
                        {
                            "mask": np.zeros((10, 10), dtype=np.float32),
                            "raw": b"abc",
                            "nan": float("nan"),
                        },
                    ),
                ),
            ),
            Item(role="assistant", parts=(TextPart("done"),)),
            Item(role="user", parts=(TextPart("next"),)),
        ),
    )
    user_prompt, history = request_to_pydantic_ai(req)
    assert user_prompt == "next"
    assert len(history) == 5  # system, user, assistant, flushed tool, assistant

    tool_call = history[2].parts[0]
    assert isinstance(tool_call, PydanticToolCallPart)
    assert tool_call.args == {"point": [1.0, 2.0], "score": "nan", "tags": [1, 2]}

    tool_ret = history[3].parts[0]
    assert isinstance(tool_ret, ToolReturnPart)
    assert tool_ret.content == {
        "mask": "<ndarray shape=(10, 10) dtype=float32>",
        "raw": "<bytes len=3>",
        "nan": "nan",
    }
    serialized = json.loads(ModelMessagesTypeAdapter.dump_json(history))
    assert len(serialized) == 5


def test_openai_adapter_converts_tool_call_thinking_and_images() -> None:
    req = Request(
        system="sys",
        items=(
            Item(
                role="user",
                parts=(TextPart("go"), ImagePart(data=_PNG, label="front")),
            ),
            Item(role="assistant", parts=(ThinkingPart("Only thinking."),)),
            Item(role="user", parts=(TextPart("act"),)),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart("Plan step 1."),
                    ToolCallPart("c1", "view_env", {"camera": "front"}),
                    ToolCallPart("c2", "segment", {"point": [1, 2]}),
                    ToolCallPart("c3", "grasp", {}),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart("c1", "view_env", {"step": 1}),
                    ImagePart(data=_PNG, label="wrist"),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart("c2", "segment", "invalid point", is_error=True),
                    ToolResultPart("c3", "grasp", None, is_error=True),
                ),
            ),
            Item(role="user", parts=(TextPart("retry"),)),
        ),
    )
    msgs = request_to_openai_messages(req, include_images=True)
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"][0] == {"type": "text", "text": "go"}
    assert msgs[1]["content"][1] == {"type": "text", "text": "[Image: front]"}
    assert msgs[1]["content"][2]["type"] == "image_url"

    # Thinking-only assistant without tool_calls keeps empty string content, not None.
    assert msgs[2] == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Only thinking.",
    }
    assert msgs[3] == {"role": "user", "content": "act"}

    assert msgs[4]["role"] == "assistant"
    assert msgs[4]["content"] is None
    assert msgs[4]["reasoning_content"] == "Plan step 1."
    assert [c["id"] for c in msgs[4]["tool_calls"]] == ["c1", "c2", "c3"]
    assert msgs[4]["tool_calls"][0]["function"]["name"] == "view_env"
    assert json.loads(msgs[4]["tool_calls"][0]["function"]["arguments"]) == {
        "camera": "front"
    }

    # All role="tool" replies precede the trailing user image message before next item.
    assert msgs[5] == {
        "role": "tool",
        "tool_call_id": "c1",
        "name": "view_env",
        "content": '{"step": 1}',
    }
    assert msgs[6] == {
        "role": "tool",
        "tool_call_id": "c2",
        "name": "segment",
        "content": "Error: invalid point",
    }
    assert msgs[7] == {
        "role": "tool",
        "tool_call_id": "c3",
        "name": "grasp",
        "content": "Error",
    }
    assert msgs[8]["role"] == "user"
    assert msgs[8]["content"][0] == {"type": "text", "text": "[Image: wrist]"}
    assert msgs[8]["content"][1]["type"] == "image_url"
    assert msgs[9] == {"role": "user", "content": "retry"}

    msgs_no_img = request_to_openai_messages(req, include_images=False)
    assert msgs_no_img[1] == {"role": "user", "content": "go"}
    assert len(msgs_no_img) == 9
    assert msgs_no_img[8] == {"role": "user", "content": "retry"}


def test_codex_flattening_preserves_thinking_tool_calls_and_results() -> None:
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("start"),)),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart("Inspect top camera."),
                    ToolCallPart("c1", "view_env", {"camera": "top"}),
                    ToolCallPart("c2", "segment", {"point": [1, 2]}),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart("c1", "view_env", {"step": 1}),
                    ImagePart(data=_PNG, label="top"),
                    TextPart("follow-up note"),
                    ToolResultPart("c2", "segment", "invalid point", is_error=True),
                ),
            ),
        ),
    )
    entries = _flatten_request_to_turn_input(req, no_images=False)
    assert len(entries) == 3
    assert entries[0]["type"] == "text"
    text = entries[0]["text"]
    assert "\n\n\n" not in text
    assert "start" in text
    assert "[Thinking]\nInspect top camera." in text
    assert '[Tool Call: view_env (id=c1)]\n{"camera": "top"}' in text
    assert '[Tool Result: view_env (id=c1)]\n{"step": 1}' in text
    assert "[top]" in text
    assert entries[1]["type"] == "image"
    assert entries[1]["url"].startswith("data:image/png;base64,")
    assert entries[2]["type"] == "text"
    assert "follow-up note" in entries[2]["text"]
    assert "[Tool Result error: segment (id=c2)]\ninvalid point" in entries[2]["text"]

    no_img_entries = _flatten_request_to_turn_input(req, no_images=True)
    assert len(no_img_entries) == 1
    no_img_text = no_img_entries[0]["text"]
    assert '[Tool Result: view_env (id=c1)]\n{"step": 1}\nfollow-up note' in no_img_text
    assert "[Tool Result error: segment (id=c2)]\ninvalid point" in no_img_text


def test_adapters_preserve_verbatim_tool_call_raw_arguments() -> None:
    raw = '{"z": 1,  "a": [3, 2]}'
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("go"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        "c1", "move_to", {"z": 1, "a": [3, 2]}, raw_arguments=raw
                    ),
                ),
            ),
            Item(role="tool", parts=(ToolResultPart("c1", "move_to", "{}"),)),
        ),
    )
    openai_msgs = request_to_openai_messages(req)
    assert openai_msgs[2]["tool_calls"][0]["function"]["arguments"] == raw

    _, pydantic_history = request_to_pydantic_ai(req)
    assert pydantic_history[2].parts[0].args == raw

    codex_entries = _flatten_request_to_turn_input(req, no_images=True)
    assert f"[Tool Call: move_to (id=c1)]\n{raw}" in codex_entries[0]["text"]


def test_openai_adapter_options_and_image_url_fn() -> None:
    from rpent.planner.context import item_to_openai_messages

    img = ImagePart(data=b"\x89PNG\r\n\x1a\nfake", media_type="image/png", label="top")
    user_item = Item(role="user", parts=(TextPart("see"), img))
    err_item = Item(
        role="tool",
        parts=(ToolResultPart("c1", "view_env", "bad args", is_error=True),),
    )
    req = Request(
        system="sys",
        items=(
            user_item,
            Item(role="assistant", parts=(ToolCallPart("c1", "view_env", {}),)),
            err_item,
        ),
    )
    first = request_to_openai_messages(
        req,
        include_tool_name=False,
        prefix_tool_error=False,
    )
    assert "name" not in first[3] and first[3]["content"] == "bad args"

    # image_url_fn preserves ImagePart.label caption consistency with base64 rendering.
    placeholder = item_to_openai_messages(
        user_item, image_url_fn=lambda part: f"placeholder://{part.label}"
    )
    assert placeholder[0]["content"] == [
        {"type": "text", "text": "see"},
        {"type": "text", "text": "[Image: top]"},
        {"type": "image_url", "image_url": {"url": "placeholder://top"}},
    ]


def test_pydantic_ai_adapter_preserves_thinking_metadata() -> None:
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("think"),)),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(
                        text="reasoning",
                        id="rs_abc",
                        signature="enc_sig",
                        provider_name="anthropic",
                        provider_details={
                            "budget": 1024,
                            "nested": {"tags": ["a", "b"]},
                        },
                    ),
                    TextPart("answer"),
                ),
            ),
            Item(role="user", parts=(TextPart("next"),)),
        ),
    )
    _, history = request_to_pydantic_ai(req)
    thinking = history[2].parts[0]
    assert isinstance(thinking, PydanticThinkingPart)
    assert thinking.content == "reasoning"
    assert thinking.id == "rs_abc"
    assert thinking.signature == "enc_sig"
    assert thinking.provider_name == "anthropic"
    assert isinstance(thinking.provider_details, dict)
    assert isinstance(thinking.provider_details["nested"], dict)
    assert isinstance(thinking.provider_details["nested"]["tags"], list)
    assert thinking.provider_details == {
        "budget": 1024,
        "nested": {"tags": ["a", "b"]},
    }
    # Mutating thawed provider_details does not affect the source ThinkingPart.
    thinking.provider_details["nested"]["tags"].append("c")
    src = req.items[1].parts[0]
    assert isinstance(src, ThinkingPart)
    assert src.provider_details is not None
    assert src.provider_details["nested"]["tags"] == ("a", "b")


def test_adapters_fall_back_on_blank_raw_arguments_and_dedup_error_prefix() -> None:
    args = {"z": 1, "a": 2}
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("go"),)),
            Item(
                role="assistant",
                parts=(ToolCallPart("c1", "move_to", args, raw_arguments="   "),),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart("c1", "move_to", "Error: bad target", is_error=True),
                ),
            ),
        ),
    )
    openai_msgs = request_to_openai_messages(req)
    assert json.loads(openai_msgs[2]["tool_calls"][0]["function"]["arguments"]) == args
    assert openai_msgs[3]["content"] == "Error: bad target"

    _, pydantic_history = request_to_pydantic_ai(req)
    assert pydantic_history[2].parts[0].args == args

    codex_entries = _flatten_request_to_turn_input(req, no_images=True)
    assert '[Tool Call: move_to (id=c1)]\n{"a": 2, "z": 1}' in codex_entries[0]["text"]


def test_openai_adapter_skips_signature_only_thinking_assistant_item() -> None:
    from rpent.planner.context import item_to_openai_messages

    sig_only = Item(
        role="assistant",
        parts=(ThinkingPart(signature="enc_only", provider_name="openai"),),
    )
    assert item_to_openai_messages(sig_only) == ()

    mixed = Item(
        role="assistant",
        parts=(
            ThinkingPart(signature="enc_only", provider_name="openai"),
            ThinkingPart(text="visible thought"),
            TextPart("reply"),
        ),
    )
    assert item_to_openai_messages(mixed) == (
        {
            "role": "assistant",
            "content": "reply",
            "reasoning_content": "visible thought",
        },
    )
