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
    UserPromptPart,
)

from rpent.planner.context.adapters import request_to_pydantic_ai
from rpent.planner.context.strategy import Request
from rpent.planner.context.types import ImagePart, Item, TextPart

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
