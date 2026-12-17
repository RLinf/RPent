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

"""Unit tests for context items, immutability, token estimation, and validation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from rpent.planner.context import (
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    Request,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    validate_request,
)
from rpent.planner.context.strategy import estimate_request_tokens
from rpent.planner.context.types import IMAGE_TOKEN_ESTIMATE

_PNG_BYTES = b"\x89PNG\r\n\x1a\npayload"
_JPEG_BYTES = b"\xff\xd8\xff\xe0payload"
_WEBP_BYTES = b"RIFF1234WEBPpayload"
_GIF_BYTES = b"GIF89apayload"


def test_item_and_tool_call_immutability() -> None:
    raw_args = {"code": "print(1)"}
    call = ToolCallPart(call_id="c1", name="python", arguments=raw_args)
    item = Item(role="assistant", parts=[call])

    raw_args["code"] = "mutated"

    assert isinstance(item.parts, tuple)
    assert call.arguments["code"] == "print(1)"

    with pytest.raises(TypeError):
        call.arguments["other"] = "nope"  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        item.role = "user"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        call.name = "other"  # type: ignore[misc]


def test_image_part_media_type_inference() -> None:
    assert ImagePart(data=_PNG_BYTES).media_type == "image/png"
    assert ImagePart(data=_JPEG_BYTES).media_type == "image/jpeg"
    assert ImagePart(data=_WEBP_BYTES).media_type == "image/webp"
    assert ImagePart(data=_GIF_BYTES).media_type == "image/gif"
    assert ImagePart(data=_PNG_BYTES, media_type="image/custom").media_type == (
        "image/custom"
    )
    assert ImagePart(data=b"").media_type == ""


def test_validate_request_accepts_valid_multiturn_conversation() -> None:
    req = Request(
        system="You are a robot planner.",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart(text="Pick up the block.", cache_boundary=True),
                    ImagePart(data=_PNG_BYTES, label="front"),
                ),
            ),
            Item(
                role="assistant",
                parts=(
                    TextPart(text="I will inspect the scene."),
                    ToolCallPart(
                        call_id="call_1",
                        name="python",
                        arguments={"code": "x = 1"},
                    ),
                    ToolCallPart(
                        call_id="call_2",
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
                        content={"ok": True},
                    ),
                    ImagePart(data=_JPEG_BYTES, label="wrist"),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id="call_2",
                        name="python",
                        content={"ok": True},
                    ),
                    TextPart(text="Cell finished."),
                ),
            ),
        ),
    )

    estimated = validate_request(req)
    assert estimated == estimate_request_tokens(req)
    assert estimated >= 2 * IMAGE_TOKEN_ESTIMATE

    req_ending_user = Request(
        system=req.system,
        items=(*req.items, Item(role="user", parts=(TextPart(text="Next step."),))),
    )
    assert validate_request(req_ending_user) == estimate_request_tokens(req_ending_user)

    req_ending_assistant = Request(
        system=req.system,
        items=(*req.items, Item(role="assistant", parts=(TextPart(text="Done."),))),
    )
    with pytest.raises(
        InvalidRequestError, match="end with role='user' or role='tool'"
    ):
        validate_request(req_ending_assistant)


@pytest.mark.parametrize(
    "request_obj",
    [
        Request(system="sys", items=()),
        Request(system="sys", items=(Item(role="user", parts=()),)),
        Request(system="sys", items=(Item(role="user", parts=(TextPart(text=""),)),)),
        Request(
            system="sys",
            items=(Item(role="user", parts=(ImagePart(data=b""),)),),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="user",
                    parts=(ImagePart(data=b"", media_type="image/png"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(Item(role="system", parts=(TextPart(text="nope"),)),),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(ImagePart(data=_PNG_BYTES),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="user",
                    parts=(ToolCallPart(call_id="c1", name="python"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="tool",
                    parts=(ToolCallPart(call_id="c1", name="python"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(ToolResultPart(call_id="c1", name="python"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="tool",
                    parts=(ToolResultPart(call_id="orphan", name="python"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(ToolCallPart(call_id="", name="python"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(ToolCallPart(call_id="c1", name=""),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(ToolCallPart(call_id="c1", name="python"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(ToolCallPart(call_id="c1", name="python"),),
                ),
                Item(
                    role="user",
                    parts=(TextPart(text="interrupted before tool result"),),
                ),
                Item(
                    role="tool",
                    parts=(ToolResultPart(call_id="c1", name="python"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(
                        ToolCallPart(call_id="c1", name="python"),
                        ToolCallPart(call_id="c2", name="python"),
                    ),
                ),
                Item(
                    role="tool",
                    parts=(ToolResultPart(call_id="c1", name="python"),),
                ),
                Item(
                    role="user",
                    parts=(TextPart(text="missing c2"),),
                ),
            ),
        ),
        Request(
            system="sys",
            items=(
                Item(
                    role="assistant",
                    parts=(ToolCallPart(call_id="dup", name="python"),),
                ),
                Item(
                    role="tool",
                    parts=(ToolResultPart(call_id="dup", name="python"),),
                ),
                Item(
                    role="assistant",
                    parts=(ToolCallPart(call_id="dup", name="python"),),
                ),
                Item(
                    role="tool",
                    parts=(ToolResultPart(call_id="dup", name="python"),),
                ),
            ),
        ),
    ],
)
def test_validate_request_rejects_invalid_requests(request_obj: Request) -> None:
    with pytest.raises(InvalidRequestError):
        validate_request(request_obj)


def test_validate_request_enforces_token_budget() -> None:
    req = Request(
        system="system",
        items=(Item(role="user", parts=(TextPart(text="a" * 300),)),),
    )
    estimated = estimate_request_tokens(req)
    assert validate_request(req, max_input_tokens=estimated) == estimated

    with pytest.raises(InputTokenBudgetExceeded) as exc_info:
        validate_request(req, max_input_tokens=estimated - 1)

    assert exc_info.value.estimated_tokens == estimated
    assert exc_info.value.limit == estimated - 1
    assert exc_info.value.partial_result is None


def test_validate_request_rejects_mismatched_tool_result_name_and_empty_tool_item() -> (
    None
):
    req_empty_name = Request(
        system="sys",
        items=(
            Item(
                role="assistant",
                parts=(ToolCallPart(call_id="c1", name="python", arguments={}),),
            ),
            Item(
                role="tool",
                parts=(ToolResultPart(call_id="c1", name="", content="ok"),),
            ),
        ),
    )
    with pytest.raises(
        InvalidRequestError, match="ToolResultPart.name must not be empty"
    ):
        validate_request(req_empty_name)

    req_mismatch = Request(
        system="sys",
        items=(
            Item(
                role="assistant",
                parts=(ToolCallPart(call_id="c1", name="python", arguments={}),),
            ),
            Item(
                role="tool",
                parts=(ToolResultPart(call_id="c1", name="other_tool", content="ok"),),
            ),
        ),
    )
    with pytest.raises(InvalidRequestError, match="does not match ToolCallPart.name"):
        validate_request(req_mismatch)

    req_no_tool_result = Request(
        system="sys",
        items=(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="tool", parts=(TextPart("not a tool result"),)),
        ),
    )
    with pytest.raises(
        InvalidRequestError,
        match="role='tool' item must contain at least one ToolResultPart",
    ):
        validate_request(req_no_tool_result)


def test_sanitize_json_value_and_dump_json_strict_handle_sets_nan_and_objects() -> None:
    import json
    from pathlib import Path

    from rpent.planner.context.types import (
        ObservationSnapshot,
        dump_json_strict,
        sanitize_json_value,
    )

    class _Custom:
        def __str__(self) -> str:
            return "custom-leaf"

    sanitized = sanitize_json_value(
        {
            "tags": {"b", "a"},
            "frozen": frozenset({1, 2}),
            "nan": float("nan"),
            "inf": float("inf"),
            "path": Path("/tmp/demo"),
            "obj": _Custom(),
        }
    )
    assert sanitized["tags"] == ["a", "b"]
    assert sanitized["frozen"] == [1, 2]
    assert sanitized["nan"] == "nan"
    assert sanitized["inf"] == "inf"
    assert sanitized["path"] == "/tmp/demo"
    assert sanitized["obj"] == "custom-leaf"

    dumped = dump_json_strict({"vals": {3, 1}, "bad": float("nan"), "obj": _Custom()})
    parsed = json.loads(dumped)
    assert parsed == {"bad": "nan", "obj": "custom-leaf", "vals": [1, 3]}

    snap = ObservationSnapshot(state={"x": float("nan"), "tags": {"z", "a"}})
    assert json.loads(snap.text) == {"tags": ["a", "z"], "x": "nan"}
