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

"""Unit tests for context types, sanitization, history store, loader, and request validation."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from rpent.planner.context.reconstructed_history import ReconstructedHistoryStrategy
from rpent.planner.context.strategy import (
    Request,
    estimate_request_tokens,
    load_strategy,
    validate_request,
)
from rpent.planner.context.types import (
    IMAGE_TOKEN_ESTIMATE,
    CellRecord,
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    estimate_tokens,
    infer_image_media_type,
    sanitize_json_value,
)

_PNG_HEADER = b"\x89PNG\r\n\x1a\npayload"
_JPEG_HEADER = b"\xff\xd8\xff\xe0payload"


def _req(*items: Item, system: str = "sys") -> Request:
    return Request(system=system, items=items)


def test_sanitize_and_dump_json_strict_handles_special_types() -> None:
    small = np.array([1, 2, 3], dtype=np.int32)
    large = np.zeros((10, 10), dtype=np.float32)
    payload = {
        "nan": float("nan"),
        "inf": math.inf,
        "bytes": b"abc",
        "set": {2, 1},
        "small": small,
        "large": large,
        "images": ["should_strip"],
    }
    cleaned = sanitize_json_value(payload, strip_keys=frozenset({"images"}))
    assert "images" not in cleaned
    assert cleaned["nan"] == "nan"
    assert cleaned["inf"] == "inf"
    assert cleaned["bytes"] == "<bytes len=3>"
    assert cleaned["set"] == [1, 2]
    assert cleaned["small"] == [1, 2, 3]
    assert cleaned["large"] == "<ndarray shape=(10, 10) dtype=float32>"
    parsed = json.loads(dump_json_strict(cleaned))
    assert parsed["small"] == [1, 2, 3]


def test_infer_image_media_type_and_estimate_tokens() -> None:
    assert infer_image_media_type(_PNG_HEADER) == "image/png"
    assert infer_image_media_type(_JPEG_HEADER) == "image/jpeg"
    assert infer_image_media_type(b"RIFF\x00\x00\x00\x00WEBP") == "image/webp"
    assert infer_image_media_type(b"unknown", fallback_name="a.jpg") == "image/jpeg"
    assert ImagePart(data=_JPEG_HEADER).media_type == "image/jpeg"

    assert estimate_tokens("abcdef", image_count=2) == 2 + 2 * IMAGE_TOKEN_ESTIMATE
    req = _req(
        Item(role="user", parts=(TextPart("hello world"), ImagePart(data=_PNG_HEADER))),
        system="system",
    )
    assert estimate_request_tokens(req) == (
        (len(b"system") + len(b"hello world")) // 3 + IMAGE_TOKEN_ESTIMATE
    )


def test_history_store_tracks_cells_notes_and_act_range() -> None:
    store = HistoryStore()
    c1 = CellRecord(
        cell_id=1, turn=1, code="robo.a()", calls=({"tool": "a"}, {"tool": "b"})
    )
    c2 = CellRecord(cell_id=2, turn=3, code="robo.c()", calls=({"tool": "c"},))
    store.append_cell(c1)
    store.append_note(2, "  thinking  ")
    store.append_note(2, "   ")
    store.append_cell(c2)

    assert c1.act_range == (0, 2)
    assert c2.act_range == (2, 3)
    assert store.cell_count == 2
    assert store.total_act_calls == 3
    assert store.notes == [(2, "thinking")]
    assert store.entries == (c1, (2, "thinking"), c2)


def test_load_strategy_builtins_and_errors() -> None:
    assert load_strategy("default") is None
    assert load_strategy(" default ") is None
    loaded = load_strategy("reconstructed_history")
    assert isinstance(loaded, ReconstructedHistoryStrategy)
    with pytest.raises(ValueError, match="non-empty"):
        load_strategy("   ")
    with pytest.raises(ValueError, match="Unsupported context strategy"):
        load_strategy("unknown_strategy")


def test_validate_request_accepts_valid_multi_turn_and_enforces_invariants() -> None:
    valid = _req(
        Item(role="user", parts=(TextPart("go"), ImagePart(data=_PNG_HEADER))),
        Item(role="assistant", parts=(ToolCallPart("c1", "python", {"code": "x=1"}),)),
        Item(role="tool", parts=(ToolResultPart("c1", "python", {"accepted": True}),)),
    )
    assert validate_request(valid) > 0

    with pytest.raises(InputTokenBudgetExceeded):
        validate_request(valid, max_input_tokens=10)

    invalid_cases = [
        _req(),
        _req(Item(role="system", parts=(TextPart("no"),))),  # type: ignore[arg-type]
        _req(Item(role="user", parts=())),
        _req(Item(role="user", parts=(TextPart(""),))),
        _req(Item(role="user", parts=(ImagePart(data=b""),))),
        _req(Item(role="assistant", parts=(ImagePart(data=_PNG_HEADER),))),
        _req(Item(role="user", parts=(ToolCallPart("c1", "python", {}),))),
        _req(Item(role="assistant", parts=(ToolCallPart("c1", "python", {}),))),
        _req(Item(role="tool", parts=(TextPart("no pending calls"),))),
        _req(Item(role="tool", parts=(ImagePart(data=_PNG_HEADER),))),
        _req(
            Item(role="assistant", parts=(ToolCallPart("c1", "python", {}),)),
            Item(role="tool", parts=(TextPart("missing tool result"),)),
        ),
        _req(Item(role="tool", parts=(ToolResultPart("orphan", "python", {}),))),
        _req(
            Item(role="assistant", parts=(ToolCallPart("c1", "python", {}),)),
            Item(role="tool", parts=(ToolResultPart("c1", "other", {}),)),
        ),
        _req(
            Item(
                role="assistant",
                parts=(
                    ToolCallPart("c1", "python", {}),
                    ToolCallPart("c1", "python", {}),
                ),
            ),
            Item(role="tool", parts=(ToolResultPart("c1", "python", {}),)),
        ),
        _req(Item(role="assistant", parts=(TextPart("ending on assistant"),))),
    ]
    for bad in invalid_cases:
        with pytest.raises(InvalidRequestError):
            validate_request(bad)
