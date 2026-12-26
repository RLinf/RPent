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

import copy
import dataclasses
import json
import math
import pickle

import numpy as np
import pytest

from rpent.planner.context import FrozenMapping as ExportedFrozenMapping
from rpent.planner.context.reconstructed_history import ReconstructedHistoryStrategy
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    ExecutionLimits,
    MessageContext,
    Request,
    TokenBudget,
    TurnContext,
    estimate_request_tokens,
    load_strategy,
    validate_request,
)
from rpent.planner.context.types import (
    IMAGE_TOKEN_ESTIMATE,
    CellRecord,
    FrozenMapping,
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    estimate_tokens,
    infer_image_media_type,
    sanitize_json_value,
)
from rpent.planner.utils.sdk import jsonable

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
    thought = ThinkingPart(text="plan", signature="enc_1", provider_name="codex")
    c1 = CellRecord(
        cell_id=1,
        turn=1,
        code="robo.a()",
        calls=({"tool": "a"}, {"tool": "b"}),
        thinking_parts=(thought,),
    )
    c2 = CellRecord(cell_id=2, turn=3, code="robo.c()", calls=({"tool": "c"},))
    store.append_cell(c1)
    store.append_note(2, "  thinking  ")
    store.append_note(2, "   ")
    store.append_cell(c2)

    assert c1.act_range == (0, 2)
    assert c1.thinking_parts == (thought,)
    assert c2.act_range == (2, 3)
    assert c2.thinking_parts == ()
    assert store.cell_count == 2
    assert store.total_act_calls == 3
    assert store.notes == [(2, "thinking")]
    assert store.entries == (c1, (2, "thinking"), c2)
    assert not hasattr(store, "thinking_for_turn")
    assert not hasattr(store, "_note_thinking")
    with pytest.raises(TypeError):
        store.append_note(4, "note", thinking_parts=(thought,))  # type: ignore[call-arg]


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
        Item(role="assistant", parts=(TextPart("working"),)),
        Item(role="user", parts=(TextPart("next"),)),
    )
    assert validate_request(valid) > 0

    with pytest.raises(InputTokenBudgetExceeded):
        validate_request(valid, max_input_tokens=10)

    invalid_cases = [
        _req(),
        _req(Item(role="system", parts=(TextPart("no"),))),  # type: ignore[arg-type]
        _req(Item(role="tool", parts=(TextPart("no tool role"),))),
        _req(Item(role="user", parts=())),
        _req(Item(role="user", parts=(TextPart(""),))),
        _req(Item(role="user", parts=(ImagePart(data=b""),))),
        _req(Item(role="assistant", parts=(ImagePart(data=_PNG_HEADER),))),
        _req(Item(role="user", parts=(ToolCallPart("c1", "python", {}),))),
        _req(Item(role="assistant", parts=(TextPart("ending on assistant"),))),
    ]
    for bad in invalid_cases:
        with pytest.raises(InvalidRequestError):
            validate_request(bad)


def test_validate_request_supports_tool_call_and_thinking_pairing() -> None:
    single_turn = _req(
        Item(role="user", parts=(TextPart("look around"),)),
        Item(
            role="assistant",
            parts=(
                ThinkingPart("Need a top view first."),
                ToolCallPart("c1", "view_env", {"camera": "top"}),
            ),
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart("c1", "view_env", {"step": 1}),
                ImagePart(data=_PNG_HEADER, label="top"),
            ),
        ),
    )
    tokens = validate_request(single_turn)
    assert tokens > IMAGE_TOKEN_ESTIMATE
    assert estimate_request_tokens(single_turn) == tokens

    parallel_separate = _req(
        Item(role="user", parts=(TextPart("inspect"),)),
        Item(
            role="assistant",
            parts=(
                ToolCallPart("c1", "segment", {"camera": "top"}),
                ToolCallPart("c2", "segment", {"camera": "wrist"}),
            ),
        ),
        Item(role="tool", parts=(ToolResultPart("c1", "segment", {"mask_id": "m1"}),)),
        Item(role="tool", parts=(ToolResultPart("c2", "segment", {"mask_id": "m2"}),)),
    )
    assert validate_request(parallel_separate) > 0

    parallel_batched_then_user = _req(
        Item(role="user", parts=(TextPart("inspect"),)),
        Item(
            role="assistant",
            parts=(
                ToolCallPart("c1", "segment", {}),
                ToolCallPart("c2", "view_env", {}),
            ),
        ),
        Item(
            role="tool",
            parts=(
                ToolResultPart("c1", "segment", "bad args", is_error=True),
                ToolResultPart("c2", "view_env", '{"step": 0}'),
            ),
        ),
        Item(role="user", parts=(TextPart("try again"),)),
    )
    assert validate_request(parallel_batched_then_user) > 0


def test_validate_request_rejects_broken_tool_pairing_and_invalid_parts() -> None:
    invalid_cases = [
        # Orphan tool result without preceding assistant ToolCallPart
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
        ),
        # Mismatched call_id
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ToolCallPart("c1", "view_env", {}),)),
            Item(role="tool", parts=(ToolResultPart("c2", "view_env", "{}"),)),
        ),
        # Matching call_id with mismatched tool name
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ToolCallPart("c1", "view_env", {}),)),
            Item(role="tool", parts=(ToolResultPart("c1", "segment", "{}"),)),
        ),
        # Duplicate ToolCallPart call_id in same assistant item
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart("c1", "view_env", {}),
                    ToolCallPart("c1", "segment", {}),
                ),
            ),
            Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
        ),
        # Duplicate ToolResultPart for already-answered call_id
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ToolCallPart("c1", "view_env", {}),)),
            Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
            Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
        ),
        # Unmatched pending ToolCallPart before next user item
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart("c1", "view_env", {}),
                    ToolCallPart("c2", "segment", {}),
                ),
            ),
            Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
            Item(role="user", parts=(TextPart("skip c2"),)),
        ),
        # ThinkingPart outside assistant or empty
        _req(Item(role="user", parts=(ThinkingPart("not allowed"),))),
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ThinkingPart(""),)),
            Item(role="user", parts=(TextPart("next"),)),
        ),
        # Empty ToolCallPart / ToolResultPart identifiers
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ToolCallPart("", "view_env", {}),)),
            Item(role="user", parts=(TextPart("next"),)),
        ),
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ToolCallPart("c1", "", {}),)),
            Item(role="user", parts=(TextPart("next"),)),
        ),
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ToolCallPart("c1", "view_env", {}),)),
            Item(role="tool", parts=(ToolResultPart("c1", "", "{}"),)),
        ),
        # ToolResultPart in assistant item
        _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(role="assistant", parts=(ToolResultPart("c1", "view_env", "{}"),)),
            Item(role="user", parts=(TextPart("next"),)),
        ),
    ]
    for bad in invalid_cases:
        with pytest.raises(InvalidRequestError):
            validate_request(bad)


def test_base_context_strategy_defaults_and_token_budget_validation() -> None:
    base = BaseContextStrategy()
    assert base.context_type is TurnContext
    limits = ExecutionLimits(max_turns=10, code_timeout_s=30.0, code_max_calls=5)
    ctx = TurnContext(
        turn=0,
        task_prompt="hello",
        system_prompt="sys",
        events=HistoryStore(),
        observation=None,
        limits=limits,
        budget=TokenBudget(window=100),
        extra_instruction=None,
    )
    assert ctx.limits is limits
    assert ctx.budget.window == 100
    assert not hasattr(ctx.budget, "current_tokens")
    assert not hasattr(ctx.budget, "force_compact")
    with pytest.raises(NotImplementedError):
        base.build_request(ctx)

    recon = ReconstructedHistoryStrategy()
    assert recon.context_type is TurnContext

    with pytest.raises(TypeError):
        TurnContext(turn=0, system_prompt="sys")  # type: ignore[call-arg]

    for bad_window in (0, -1, True):
        with pytest.raises(ValueError, match="window"):
            TokenBudget(window=bad_window)  # type: ignore[arg-type]


def test_base_context_strategy_generic_context_type_inference() -> None:
    from typing import Generic, TypeVar

    from rpent.planner.context.prefix_compaction import PrefixCompactionStrategy

    class _DefaultStrategy(BaseContextStrategy):
        pass

    class _MessageStrategy(BaseContextStrategy[MessageContext]):
        pass

    class _TurnStrategy(BaseContextStrategy[TurnContext]):
        pass

    class _PrefixSub(PrefixCompactionStrategy):
        pass

    class _ReconstructedSub(ReconstructedHistoryStrategy):
        pass

    assert _DefaultStrategy.context_type is TurnContext
    assert _MessageStrategy.context_type is MessageContext
    assert _TurnStrategy.context_type is TurnContext
    assert _PrefixSub.context_type is MessageContext
    assert _ReconstructedSub.context_type is TurnContext

    CtxVar = TypeVar("CtxVar", TurnContext, MessageContext)

    class _Intermediate(BaseContextStrategy[CtxVar], Generic[CtxVar]):
        pass

    class _LeafMessage(_Intermediate[MessageContext]):
        pass

    class _LeafTurn(_Intermediate[TurnContext]):
        pass

    assert _LeafMessage.context_type is MessageContext
    assert _LeafTurn.context_type is TurnContext

    with pytest.raises(TypeError):

        class _Conflict(BaseContextStrategy[MessageContext]):
            context_type = TurnContext

    with pytest.raises(TypeError):

        class _InvalidAttr(BaseContextStrategy):
            context_type = str  # type: ignore[assignment]

    with pytest.raises(TypeError):

        class _InvalidGenericArg(BaseContextStrategy[str]):  # type: ignore[type-var]
            pass


def test_validate_request_checks_tool_call_raw_arguments() -> None:
    from rpent.planner.context.types import dump_json_strict, estimate_tokens

    args = {"z": 1, "a": 2}
    raw = '{\n    "z": 1,\n    "a": 2\n}' + (" " * 80)
    req_without_raw = _req(
        Item(role="user", parts=(TextPart("hi"),)),
        Item(role="assistant", parts=(ToolCallPart("c1", "view_env", args),)),
        Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
    )
    req_with_raw = _req(
        Item(role="user", parts=(TextPart("hi"),)),
        Item(
            role="assistant",
            parts=(ToolCallPart("c1", "view_env", args, raw_arguments=raw),),
        ),
        Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
    )
    tokens_without = validate_request(req_without_raw)
    tokens_with = validate_request(req_with_raw)
    assert tokens_with > tokens_without
    assert tokens_with - tokens_without == (
        estimate_tokens(raw) - estimate_tokens(dump_json_strict(args))
    )

    for bad_raw in (123, "", "   "):
        bad = _req(
            Item(role="user", parts=(TextPart("hi"),)),
            Item(
                role="assistant",
                parts=(ToolCallPart("c1", "view_env", {}, raw_arguments=bad_raw),),  # type: ignore[arg-type]
            ),
            Item(role="tool", parts=(ToolResultPart("c1", "view_env", "{}"),)),
        )
        with pytest.raises(InvalidRequestError, match="raw_arguments"):
            validate_request(bad)


def test_frozen_mapping_immutability_hash_pickle_and_jsonable() -> None:
    assert ExportedFrozenMapping is FrozenMapping
    raw = {"budget": 1024, "nested": {"k": "v", "items": [1, {"x": 2}]}}
    fm = FrozenMapping(raw)
    # Mutating source does not affect FrozenMapping.
    raw["budget"] = 0
    raw["nested"]["items"].append(3)  # type: ignore[attr-defined]

    assert fm["budget"] == 1024
    assert isinstance(fm["nested"], FrozenMapping)
    assert isinstance(fm["nested"]["items"], tuple)
    assert isinstance(fm["nested"]["items"][1], FrozenMapping)
    assert fm["nested"]["items"] == (1, FrozenMapping({"x": 2}))

    with pytest.raises(TypeError):
        fm["budget"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        fm["nested"]["k"] = "other"  # type: ignore[index]

    fm_equal = FrozenMapping(
        {"budget": 1024, "nested": {"k": "v", "items": (1, {"x": 2})}}
    )
    assert fm == fm_equal
    assert hash(fm) == hash(fm_equal)

    copied = copy.deepcopy(fm)
    assert isinstance(copied, FrozenMapping)
    assert copied == fm

    unpickled = pickle.loads(pickle.dumps(fm))
    assert isinstance(unpickled, FrozenMapping)
    assert unpickled == fm

    tp = ThinkingPart(text="plan", signature="enc_1", provider_details=raw)
    assert isinstance(tp.provider_details, FrozenMapping)
    as_dict = dataclasses.asdict(tp)
    assert as_dict["provider_details"]["budget"] == 0
    dumped = json.dumps(jsonable(tp))
    assert json.loads(dumped)["provider_details"]["nested"]["items"] == [
        1,
        {"x": 2},
        3,
    ]


def test_validate_request_thinking_metadata_and_estimate_tokens() -> None:
    sig_only = _req(
        Item(role="user", parts=(TextPart("go"),)),
        Item(
            role="assistant",
            parts=(ThinkingPart(signature="ab", provider_name="codex"),),
        ),
        Item(role="user", parts=(TextPart("next"),)),
    )
    details_only = _req(
        Item(role="user", parts=(TextPart("go"),)),
        Item(
            role="assistant",
            parts=(ThinkingPart(provider_details={"budget": 1}),),
        ),
        Item(role="user", parts=(TextPart("next"),)),
    )
    empty_meta = _req(
        Item(role="user", parts=(TextPart("go"),)),
        Item(
            role="assistant",
            parts=(ThinkingPart(text="", signature="", provider_details={}),),
        ),
        Item(role="user", parts=(TextPart("next"),)),
    )
    base_req = _req(
        Item(role="user", parts=(TextPart("go"),)),
        Item(role="user", parts=(TextPart("next"),)),
    )
    base_tokens = validate_request(base_req)
    assert validate_request(sig_only) == base_tokens + 1
    assert validate_request(details_only) >= base_tokens + 1
    with pytest.raises(InvalidRequestError):
        validate_request(empty_meta)

    # Non-empty part.text avoids double-counting summary/raw_content in provider_details.
    text_only_req = _req(
        Item(role="user", parts=(TextPart("go"),)),
        Item(
            role="assistant",
            parts=(ThinkingPart(text="thought body here"),),
        ),
        Item(role="user", parts=(TextPart("next"),)),
    )
    text_with_redundant_meta = _req(
        Item(role="user", parts=(TextPart("go"),)),
        Item(
            role="assistant",
            parts=(
                ThinkingPart(
                    text="thought body here",
                    provider_details={
                        "summary": ("summary one", "summary two"),
                        "raw_content": ("detail one", "detail two"),
                    },
                ),
            ),
        ),
        Item(role="user", parts=(TextPart("next"),)),
    )
    assert estimate_request_tokens(text_with_redundant_meta) == estimate_request_tokens(
        text_only_req
    )


def test_context_package_import_stays_lightweight() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "import rpent.planner.context as ctx; "
        "assert not hasattr(ctx, 'BaseCompactionStrategy'); "
        "assert not hasattr(ctx, 'ContextSource'); "
        "from rpent.planner.context import MessageContext, Request; "
        "assert MessageContext is not None and Request is not None; "
        "assert 'rpent.tools' not in sys.modules and 'imageio' not in sys.modules; "
        "from rpent.planner.context import ReconstructedHistoryStrategy; "
        "assert ReconstructedHistoryStrategy is not None"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
