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

"""Golden tests for the neutral ``Request`` -> Pydantic AI message adapter."""

from __future__ import annotations

from pydantic_ai import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    ToolReturnPart,
)
from pydantic_ai import TextPart as PydanticTextPart
from pydantic_ai import ToolCallPart as PydanticToolCallPart
from pydantic_ai.messages import CachePoint, SystemPromptPart, UserPromptPart

from rpent.planner.context import (
    ImagePart,
    Item,
    Request,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from rpent.planner.context.adapters import request_to_pydantic_ai

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_adapter_system_and_multipart_user_with_cache_boundary_and_image() -> None:
    req = Request(
        system="SYS_PROMPT",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("STATIC_PREFIX", cache_boundary=True),
                    TextPart("DYNAMIC_SUFFIX"),
                    ImagePart(data=_TINY_PNG, label="front_cam"),
                ),
            ),
        ),
    )

    user_prompt, history = request_to_pydantic_ai(req)

    assert len(history) == 1
    sys_msg = history[0]
    assert isinstance(sys_msg, ModelRequest)
    assert len(sys_msg.parts) == 1
    assert isinstance(sys_msg.parts[0], SystemPromptPart)
    assert sys_msg.parts[0].content == "SYS_PROMPT"

    assert isinstance(user_prompt, list)
    assert user_prompt[0] == "STATIC_PREFIX"
    assert isinstance(user_prompt[1], CachePoint)
    assert user_prompt[2] == "DYNAMIC_SUFFIX"
    assert user_prompt[3] == "[Image: front_cam]"
    assert isinstance(user_prompt[4], BinaryContent)
    assert user_prompt[4].data == _TINY_PNG
    assert user_prompt[4].media_type == "image/png"


def test_adapter_include_images_false_omits_images_and_labels() -> None:
    req = Request(
        system="",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("OBS"),
                    ImagePart(data=_TINY_PNG, label="wrist"),
                ),
            ),
        ),
    )

    user_prompt, history = request_to_pydantic_ai(req, include_images=False)
    assert history == []
    assert user_prompt == "OBS"


def test_adapter_multi_turn_history_assistant_tool_call_and_tool_result() -> None:
    req = Request(
        system="SYS",
        items=(
            Item(
                role="user",
                parts=(TextPart("TASK", cache_boundary=True),),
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
                        content={"status": "ok", "stdout": "1"},
                        is_error=False,
                    ),
                    ImagePart(data=_TINY_PNG, label="after_cell"),
                ),
            ),
            Item(
                role="user",
                parts=(TextPart("Next step?"),),
            ),
        ),
    )

    user_prompt, history = request_to_pydantic_ai(req)
    assert user_prompt == "Next step?"
    assert len(history) == 4

    assert isinstance(history[0], ModelRequest)
    assert isinstance(history[0].parts[0], SystemPromptPart)
    assert history[0].parts[0].content == "SYS"

    assert isinstance(history[1], ModelRequest)
    assert isinstance(history[1].parts[0], UserPromptPart)
    hist_user = list(history[1].parts[0].content)
    assert hist_user[0] == "TASK"
    assert isinstance(hist_user[1], CachePoint)

    assert isinstance(history[2], ModelResponse)
    assert isinstance(history[2].parts[0], PydanticTextPart)
    assert history[2].parts[0].content == "Running cell 1."
    assert isinstance(history[2].parts[1], PydanticToolCallPart)
    assert history[2].parts[1].tool_name == "python"
    assert history[2].parts[1].args == {"code": "x = 1\n"}
    assert history[2].parts[1].tool_call_id == "call_1"

    assert isinstance(history[3], ModelRequest)
    assert isinstance(history[3].parts[0], ToolReturnPart)
    assert history[3].parts[0].tool_name == "python"
    assert history[3].parts[0].tool_call_id == "call_1"
    assert history[3].parts[0].content == {"status": "ok", "stdout": "1"}
    assert history[3].parts[0].outcome == "success"
    assert isinstance(history[3].parts[1], UserPromptPart)
    tool_user = list(history[3].parts[1].content)
    assert tool_user[0] == "[Image: after_cell]"
    assert isinstance(tool_user[1], BinaryContent)


def test_adapter_ending_with_tool_item_returns_none_user_prompt() -> None:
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
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id="c1",
                        name="python",
                        content={"error": "boom"},
                        is_error=True,
                    ),
                ),
            ),
        ),
    )

    user_prompt, history = request_to_pydantic_ai(req)
    assert user_prompt is None
    assert len(history) == 4
    assert isinstance(history[3], ModelRequest)
    ret = history[3].parts[0]
    assert isinstance(ret, ToolReturnPart)
    assert ret.outcome == "failed"


def test_adapter_groups_consecutive_tool_items_before_user_prompt_parts() -> None:
    from pydantic_ai.messages import UserPromptPart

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

    user_prompt, history = request_to_pydantic_ai(req)
    assert user_prompt is None
    assert len(history) == 4
    tool_req = history[3]
    assert isinstance(tool_req, ModelRequest)
    assert [type(p) for p in tool_req.parts] == [
        ToolReturnPart,
        ToolReturnPart,
        UserPromptPart,
    ]
    assert [p.tool_call_id for p in tool_req.parts[:2]] == ["c1", "c2"]
    assert tool_req.parts[2].content == ["note1", "note2"]


def test_adapter_include_images_false_handles_empty_history_and_final_user_items() -> (
    None
):
    tiny_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

    # History image-only user item and final image-only user item both become "[images omitted]".
    req_with_sys = Request(
        system="SYS",
        items=(
            Item(role="user", parts=(ImagePart(data=tiny_png, label="hist"),)),
            Item(role="user", parts=(ImagePart(data=tiny_png, label="final"),)),
        ),
    )
    user_prompt, history = request_to_pydantic_ai(req_with_sys, include_images=False)
    assert user_prompt == "[images omitted]"
    assert len(history) == 2  # SystemPromptPart + history user "[images omitted]"
    assert history[1].parts[0].content == "[images omitted]"

    # When history is empty and final user item becomes empty, fallback placeholder is returned.
    req_no_sys = Request(
        system="",
        items=(Item(role="user", parts=(ImagePart(data=tiny_png, label="final"),)),),
    )
    user_prompt2, history2 = request_to_pydantic_ai(req_no_sys, include_images=False)
    assert user_prompt2 == "[images omitted]"
    assert history2 == []


def test_adapters_importable_without_pydantic_ai() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['pydantic_ai'] = None; "
        "sys.modules['pydantic_ai.messages'] = None; "
        "from rpent.planner.context.adapters import request_to_responses_payload; "
        "from rpent.planner.context.strategy import Request; "
        "from rpent.planner.context.types import Item, TextPart; "
        "p = request_to_responses_payload("
        "Request(system='SYS', items=(Item(role='user', parts=(TextPart('hi'),)),))"
        "); "
        "assert p.base_instructions == 'SYS'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
