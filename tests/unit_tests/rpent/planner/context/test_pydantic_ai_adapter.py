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

"""Unit tests for ``request_to_pydantic_ai`` adapter."""

from __future__ import annotations

from pydantic_ai.messages import (
    BinaryContent,
    CachePoint,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart

from rpent.planner.context.adapters import request_to_pydantic_ai
from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)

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


def test_multi_turn_batches_consecutive_tool_items() -> None:
    req = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("turn 1"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart("c1", "python", {"code": "a=1"}),
                    ToolCallPart("c2", "python", {"code": "b=2"}),
                ),
            ),
            Item(role="tool", parts=(ToolResultPart("c1", "python", {"ok": True}),)),
            Item(
                role="tool",
                parts=(
                    ToolResultPart("c2", "python", {"error": "bad"}, is_error=True),
                    TextPart("extra note"),
                ),
            ),
        ),
    )
    user_prompt, history = request_to_pydantic_ai(req)
    assert user_prompt is None
    assert len(history) == 4  # system, user, assistant, batched tool
    assert isinstance(history[2], ModelResponse)
    assert all(isinstance(p, PydanticToolCallPart) for p in history[2].parts)
    tool_req = history[3]
    assert isinstance(tool_req, ModelRequest)
    returns = [p for p in tool_req.parts if isinstance(p, ToolReturnPart)]
    assert len(returns) == 2
    assert returns[0].outcome == "success"
    assert returns[1].outcome == "failed"
    assert any(isinstance(p, UserPromptPart) for p in tool_req.parts)
