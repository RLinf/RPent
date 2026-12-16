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

"""Unit tests for stateless execution history storage and JSONL prompt rendering."""

from __future__ import annotations

import json
from typing import Any

from rpent.planner.context import (
    CellRecord,
    ExecutionLimits,
    HistoryStore,
    TokenBudget,
    TurnContext,
)
from rpent.planner.context.history_first import (
    BUDGET_SCOPE_NOTE,
    HistoryFirstStrategy,
)
from rpent.planner.context.types import (
    DEFAULT_MAX_INPUT_TOKENS,
    ImagePart,
    ObservationSnapshot,
)


def _render_parts(
    *,
    task_prompt: str,
    history: HistoryStore,
    observation: ObservationSnapshot,
    turn: int,
    max_turns: int,
    namespace_epoch: int = 0,
    execution_limits: dict[str, Any] | None = None,
    context_window: int | None = None,
    system_prompt: str = "",
    extra_instruction: str | None = None,
    strategy: HistoryFirstStrategy | None = None,
) -> tuple[str, str]:
    limit = DEFAULT_MAX_INPUT_TOKENS if context_window is None else context_window
    limits_dict: dict[str, Any] = {
        "max_cells": max_turns,
        **(dict(execution_limits) if execution_limits is not None else {}),
    }
    ctx = TurnContext(
        turn=turn,
        task_prompt=task_prompt,
        system_prompt=system_prompt,
        events=history,
        observation=observation,
        namespace_epoch=namespace_epoch,
        namespace_vars=None,
        limits=ExecutionLimits(
            max_turns=max_turns,
            code_timeout_s=float(limits_dict.get("timeout_s") or 0.0),
            code_max_calls=int(limits_dict.get("max_act_calls") or 0),
        ),
        budget=TokenBudget(window=limit),
        extra_instruction=extra_instruction,
    )
    active_strategy = strategy if strategy is not None else HistoryFirstStrategy()
    static_prefix, dynamic_suffix, _ = active_strategy._render_parts(ctx)
    return static_prefix, dynamic_suffix


def _render_prompt(**kwargs: Any) -> str:
    static_prefix, dynamic_suffix = _render_parts(**kwargs)
    return static_prefix + dynamic_suffix


def _parse_rendered_prompt(
    rendered: str,
) -> tuple[str, list[dict[str, Any]], dict[str, Any], str | None]:
    """Split a rendered history-first prompt into sections."""
    header = "FULL_FEEDBACK\n"
    assert rendered.startswith(header)
    rest = rendered[len(header) :]

    task_marker = "TASK:\n"
    history_marker = (
        "Prior cells and their complete ACT receipts, in execution order:\n"
    )
    current_marker = "CURRENT_CONTEXT (latest state, limits and budget):\n"
    instruction_marker = "\n\nINSTRUCTION:\n"

    assert rest.startswith(task_marker)
    rest = rest[len(task_marker) :]
    task_text, rest = rest.split("\n" + history_marker, 1)
    history_block, current_and_tail = rest.split(current_marker, 1)

    extra_instruction: str | None = None
    if instruction_marker in current_and_tail:
        current_json, extra_instruction = current_and_tail.split(instruction_marker, 1)
    else:
        current_json = current_and_tail

    history_entries = [
        json.loads(line) for line in history_block.splitlines() if line.strip()
    ]
    current_context = json.loads(current_json)
    return task_text, history_entries, current_context, extra_instruction


def test_render_empty_history_and_current_context_fields() -> None:
    store = HistoryStore()
    obs = ObservationSnapshot(
        state={"ee_pos": [0.1, 0.2, 0.3], "gripper": "open"},
        text='{"ee_pos": [0.1, 0.2, 0.3], "gripper": "open"}',
        images=(
            ImagePart(label="Current camera: front", data=b"\x89PNG\r\n\x1a\n123"),
        ),
        step_index=0,
    )

    rendered = _render_prompt(
        task_prompt="  Pick up the red cube.  ",
        history=store,
        observation=obs,
        turn=0,
        max_turns=25,
        namespace_epoch=2,
        execution_limits={"timeout_s": 600.0, "max_act_calls": 32},
    )

    task_text, entries, ctx, extra = _parse_rendered_prompt(rendered)
    assert task_text == "Pick up the red cube."
    assert entries == []
    assert extra is None
    assert ctx["turn"] == 0
    assert ctx["namespace_epoch"] == 2
    assert ctx["limits"] == {
        "max_cells": 25,
        "timeout_s": 600.0,
        "max_act_calls": 32,
    }
    assert ctx["budget"] == {
        "task_cells_limit": 25,
        "task_cells_executed": 0,
        "task_cells_remaining": 25,
        "act_calls_per_cell_limit": 32,
        "execution_seconds_per_cell": 600.0,
        "scope": BUDGET_SCOPE_NOTE,
    }
    assert ctx["observation"] == {"ee_pos": [0.1, 0.2, 0.3], "gripper": "open"}
    assert ctx["step_index"] == 0
    assert ctx["attached_images"] == ["Current camera: front"]


def test_calls_projection_continuous_act_range_and_no_process_logs() -> None:
    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=0,
            code="res = robo.sense()\nrobo.move(dx=0.1)\n",
            epoch=0,
            calls=(
                {
                    "tool": "sense",
                    "arguments": {"camera": "front", "primitive": "ignored"},
                    "result": {
                        "result": {
                            "ok": True,
                            "image": "raw-base64",
                            "nested": {"images": ["a", "b"], "value": 3},
                        },
                        "state": {"repeated_state": [1, 2, 3]},
                    },
                },
                {
                    "tool": "move",
                    "arguments": {"dx": 0.1},
                    "result": {
                        "moved": True,
                        "state": {"kept_without_result_key": True},
                        "image": "top-level-img",
                    },
                    "error": "soft warning",
                },
            ),
            elapsed_s=1.23456,
            stop_reason="completed",
            assistant_note="Checking joint state first.",
        )
    )
    store.append_cell(
        CellRecord(
            cell_id=2,
            turn=1,
            code="x = 42",
            epoch=0,
            calls=(),
            elapsed_s=0.05,
            stop_reason="completed",
        )
    )
    store.append_cell(
        CellRecord(
            cell_id=3,
            turn=2,
            code="robo.grasp()",
            epoch=1,
            namespace_reset=True,
            calls=(
                {
                    "tool": "grasp",
                    "arguments": {"force": 5},
                    "error": "GripperError: slip",
                },
            ),
            elapsed_s=2.5,
            stop_reason="exception",
            error="RuntimeError: grasp failed",
            finished=False,
        )
    )

    assert store.cell_count == 3
    assert store.total_act_calls == 3
    assert [rec.act_range for rec in store.cells] == [(0, 2), (2, 2), (2, 3)]

    obs = ObservationSnapshot(state=None, text="No observation steps recorded yet.")
    rendered = _render_prompt(
        task_prompt="Stack blocks.",
        history=store,
        observation=obs,
        turn=3,
        max_turns=10,
        namespace_epoch=1,
        execution_limits={"timeout_s": 120.0, "max_act_calls": 16, "max_cells": 10},
    )

    _, entries, ctx, _ = _parse_rendered_prompt(rendered)
    assert len(entries) == 3

    # Verify structured_no_process_logs.v1: no stdout/stderr in any cell event.
    for entry in entries:
        cell = entry["cell"]
        assert "stdout" not in cell
        assert "stderr" not in cell

    e1, e2, e3 = entries
    assert e1["cell"]["cell_id"] == "cell_000001"
    assert e1["cell"]["cell"] == 1
    assert e1["cell"]["turn"] == 0
    assert e1["cell"]["epoch"] == 0
    assert e1["cell"]["act_range"] == [0, 2]
    assert e1["cell"]["primitive_call_count"] == 2
    assert e1["cell"]["elapsed_s"] == 1.2346
    assert e1["cell"]["stop_reason"] == "completed"
    assert e1["cell"]["assistant_note"] == "Checking joint state first."
    assert e1["act_feedback"] == [
        {
            "act": {"primitive": "sense", "camera": "front"},
            "result": {"ok": True, "nested": {"value": 3}},
        },
        {
            "act": {"primitive": "move", "dx": 0.1},
            "result": {
                "moved": True,
                "state": {"kept_without_result_key": True},
                "error": "soft warning",
            },
        },
    ]

    assert e2["cell"]["cell_id"] == "cell_000002"
    assert e2["cell"]["act_range"] == [2, 2]
    assert e2["act_feedback"] == []

    assert e3["cell"]["cell_id"] == "cell_000003"
    assert e3["cell"]["act_range"] == [2, 3]
    assert e3["cell"]["epoch"] == 1
    assert e3["cell"]["namespace_reset"] is True
    assert e3["cell"]["stop_reason"] == "exception"
    assert e3["cell"]["error"] == "RuntimeError: grasp failed"
    assert e3["act_feedback"] == [
        {
            "act": {"primitive": "grasp", "force": 5},
            "result": {"error": "GripperError: slip"},
        }
    ]

    assert ctx["budget"]["task_cells_executed"] == 3
    assert ctx["budget"]["task_cells_remaining"] == 7
    assert ctx["observation"] == "No observation steps recorded yet."


def test_append_cell_computes_continuous_act_range() -> None:
    store = HistoryStore()
    rec = CellRecord(
        cell_id=1,
        turn=0,
        code="robo.sense()",
        calls=({"tool": "sense", "arguments": {}, "result": {"ok": True}},),
        act_range=(0, 3),
    )
    store.append_cell(rec)
    assert rec.act_range == (0, 1)


def test_timeline_ordering_notes_and_extra_instruction() -> None:
    store = HistoryStore()
    store.append_cell(CellRecord(cell_id=1, turn=0, code="a = 1"))
    store.append_note(0, "   ")
    store.append_note(1, "Inspecting scene before moving.")
    store.append_cell(
        CellRecord(
            cell_id=2,
            turn=2,
            code="robo.finish(success=True)",
            calls=({"tool": "finish", "arguments": {"success": True}, "result": {}},),
            stop_reason="finished",
            finished=True,
        )
    )

    assert store.notes == [(1, "Inspecting scene before moving.")]
    obs = ObservationSnapshot(state={"step": 2}, text='{"step": 2}')

    rendered = _render_prompt(
        task_prompt="Finish task.",
        history=store,
        observation=obs,
        turn=3,
        max_turns=5,
        extra_instruction="  Return a single python tool call now.  ",
    )
    _, entries, _, extra = _parse_rendered_prompt(rendered)
    assert extra == "Return a single python tool call now."
    assert entries[0]["cell"]["cell_id"] == "cell_000001"
    assert entries[1] == {
        "assistant_note": {"turn": 1, "text": "Inspecting scene before moving."}
    }
    assert entries[2]["cell"]["cell_id"] == "cell_000002"
    assert entries[2]["cell"]["finished"] is True
    assert entries[2]["cell"]["stop_reason"] == "finished"

    # Whitespace-only extra_instruction is omitted.
    rendered_no_extra = _render_prompt(
        task_prompt="Finish task.",
        history=store,
        observation=obs,
        turn=3,
        max_turns=5,
        extra_instruction="   \n  ",
    )
    _, _, _, extra_none = _parse_rendered_prompt(rendered_no_extra)
    assert extra_none is None


def test_history_sanitizes_non_finite_floats_with_strict_json() -> None:
    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=0,
            code="robo.move(dx=float('nan'))",
            calls=(
                {
                    "tool": "move",
                    "arguments": {"dx": float("nan"), "dy": float("inf")},
                    "result": {
                        "distance": float("-inf"),
                        "nested": [1.0, float("nan")],
                    },
                },
            ),
        )
    )
    obs = ObservationSnapshot(
        state={"ee_pos": [0.1, float("nan"), float("inf")]},
        text="obs",
    )

    rendered = _render_prompt(
        task_prompt="Handle non-finite floats.",
        history=store,
        observation=obs,
        turn=1,
        max_turns=5,
    )

    def _reject_constant(token: str) -> Any:
        raise AssertionError(f"invalid JSON token emitted: {token}")

    # Parse every JSON line with strict constant rejection (no bare NaN/Infinity).
    _, entries, ctx, _ = _parse_rendered_prompt(rendered)
    for line in rendered.splitlines():
        if line.startswith("{"):
            json.loads(line, parse_constant=_reject_constant)

    assert entries[0]["act_feedback"][0]["act"]["dx"] == "nan"
    assert entries[0]["act_feedback"][0]["act"]["dy"] == "inf"
    assert entries[0]["act_feedback"][0]["result"]["distance"] == "-inf"
    assert entries[0]["act_feedback"][0]["result"]["nested"] == [1.0, "nan"]
    assert ctx["observation"]["ee_pos"] == [0.1, "nan", "inf"]


def test_strip_bulky_fields_replaces_raw_bytes_and_large_arrays() -> None:
    """_strip_bulky_fields replaces raw bytes and large ndarrays under any key."""

    class _FakeArray:
        def __init__(self, shape: tuple[int, ...], dtype: str = "float32") -> None:
            self.shape = shape
            self.dtype = dtype

        def tolist(self) -> list[Any]:
            return [1.0, 2.0, 3.0]

    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=1,
            code="robo.sense()",
            calls=(
                {
                    "tool": "sense",
                    "arguments": {},
                    "result": {
                        "raw_bytes": b"\x00\x01\x02\x03\x04",
                        "depth_map": _FakeArray((480, 640)),
                        "small_vec": _FakeArray((3,)),
                    },
                },
            ),
        )
    )
    obs = ObservationSnapshot(state={"ok": True}, text="obs")
    rendered = _render_prompt(
        task_prompt="Inspect.",
        history=store,
        observation=obs,
        turn=1,
        max_turns=5,
    )
    _, entries, _, _ = _parse_rendered_prompt(rendered)
    res = entries[0]["act_feedback"][0]["result"]
    assert res["raw_bytes"] == "<bytes len=5>"
    assert res["depth_map"] == "<ndarray shape=(480, 640) dtype=float32>"
    assert res["small_vec"] == [1.0, 2.0, 3.0]


def test_history_sanitizes_bulky_bytes_and_ndarrays_in_call_arguments() -> None:
    """Call arguments replace bytes/large ndarrays with placeholders without dropping keys."""

    class _FakeArray:
        def __init__(self, shape: tuple[int, ...], dtype: str = "uint8") -> None:
            self.shape = shape
            self.dtype = dtype

        def tolist(self) -> list[Any]:
            return [1, 2, 3]

    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=1,
            code="robo.apply_mask(mask=arr, payload=buf, image='front_cam', vec=small)",
            calls=(
                {
                    "tool": "apply_mask",
                    "arguments": {
                        "mask": _FakeArray((480, 640)),
                        "payload": b"\x01\x02\x03\x04\x05\x06",
                        "image": "front_cam",
                        "vec": _FakeArray((3,), dtype="int32"),
                    },
                    "result": {"ok": True},
                },
            ),
        )
    )
    obs = ObservationSnapshot(state={"ok": True}, text="obs")
    rendered = _render_prompt(
        task_prompt="Apply mask.",
        history=store,
        observation=obs,
        turn=1,
        max_turns=5,
    )
    _, entries, _, _ = _parse_rendered_prompt(rendered)
    act = entries[0]["act_feedback"][0]["act"]
    assert act["mask"] == "<ndarray shape=(480, 640) dtype=uint8>"
    assert act["payload"] == "<bytes len=6>"
    assert act["image"] == "front_cam"
    assert act["vec"] == [1, 2, 3]


def test_history_sanitizes_non_string_mapping_keys_and_non_deepcopyable_values() -> (
    None
):
    """Mixed/non-string mapping keys and non-deepcopyable objects do not crash JSON rendering."""
    from pathlib import Path

    class _NoDeepCopy:
        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            del memo
            raise TypeError("cannot deepcopy _NoDeepCopy")

        def __str__(self) -> str:
            return "<opaque-handle>"

    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=1,
            code="robo.inspect(cfg={0: 'a', 'b': 1})",
            calls=(
                {
                    "tool": "inspect",
                    "arguments": {
                        "cfg": {0: "a", "b": 1, (1, 2): Path("/tmp/demo")},
                        "handle": _NoDeepCopy(),
                    },
                    "result": {
                        "ok": True,
                        "image": "should-be-stripped",
                        "nested": {1: "one", "two": _NoDeepCopy()},
                    },
                },
            ),
        )
    )
    obs = ObservationSnapshot(
        state={"step": 1, (3, 4): _NoDeepCopy()},
        text="obs",
    )
    rendered = _render_prompt(
        task_prompt="Inspect state",
        history=store,
        observation=obs,
        turn=2,
        max_turns=5,
    )
    _, entries, current_ctx, _ = _parse_rendered_prompt(rendered)
    act = entries[0]["act_feedback"][0]["act"]
    res = entries[0]["act_feedback"][0]["result"]
    assert act["cfg"] == {"0": "a", "b": 1, "(1, 2)": "/tmp/demo"}
    assert act["handle"] == "<opaque-handle>"
    assert "image" not in res
    assert res["nested"] == {"1": "one", "two": "<opaque-handle>"}
    assert current_ctx["observation"]["(3, 4)"] == "<opaque-handle>"
