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

"""Contract tests for exporting recorded Codex code-policy episodes to VLM samples."""

import base64
import json
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pytest

from components.tools.flywheel.export import export_vlm_samples
from components.tools.flywheel.reader import iter_jsonl
from components.tools.flywheel.vlm_codex import iter_codex_code_turns
from rpent.session import EnvState, Payload
from rpent.session.codex_capture import import_codex_trace
from rpent.session.planner_capture import start_planner_task
from rpent.tools.base import ToolResult, tool
from rpent.utils import logging as logging_module
from tests.unit_tests.rpent.session.codex_trace_support import (
    CodexTrace,
    make_trace,
    record_inference,
)

SYSTEM_PROMPT = "Write Python against robo.* to complete the task."
INSTRUCTION = "Pick the salad dressing and place it in the basket."
MODEL_REQUEST = {"model": "gpt-6-astra", "input": []}
MOVE_CODE = "robo.move_to(xyz=[0.1, 0.2, 0.3])\nprint(robo.view_env_state())"
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c02"
    "0000000b4944415478da6364f80f00010501012718e3660000000049454e44ae426082"
)
PNG_B64 = base64.b64encode(PNG).decode("ascii")


@pytest.fixture(autouse=True)
def _set_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)


@tool(name="python")
def PYTHON_TOOL(code: str) -> ToolResult:
    """Execute Python code against the robot toolkit."""
    return ToolResult(data={"code": code})


def _register_python_call(
    state: EnvState,
    bridge_id: str,
    code: str,
    raw_data: dict,
    text: str,
    *,
    ended_at_s: int,
    images: int = 0,
) -> str:
    content = [{"type": "text", "text": text}] + [
        {"type": "image", "data": PNG_B64, "mimeType": "image/png"}
        for _ in range(images)
    ]
    return state.register_tool_call(
        planner_id=None,
        origin="unknown",
        name="python",
        arguments=Payload("mcp.tool_args", {"code": code}, completeness="complete"),
        raw_result=Payload(
            "rpent.tool_result",
            {"data": raw_data, "images": []},
            format_version="1",
            completeness="complete",
        ),
        feedback=Payload(
            "mcp.call_tool_result",
            {"content": content, "isError": False},
            completeness="complete",
            base64_paths={f"/content/{i}/data": "" for i in range(1, images + 1)},
        ),
        status="completed",
        ended_at=datetime.fromtimestamp(ended_at_s, timezone.utc),
        source_ids={"codex_bridge_mcp_call_id": bridge_id},
    )


def _register_episode_calls(state: EnvState) -> None:
    """Capture three Python calls, including two robot calls in the same script."""
    _register_python_call(
        state,
        "b1",
        "print(robo.view_env_state())",
        {"finished": False},
        '{"step":0}',
        ended_at_s=10,
        images=2,
    )
    move_id = _register_python_call(
        state,
        "b2",
        MOVE_CODE,
        {"finished": False},
        '{"step":1}',
        ended_at_s=16,
        images=1,
    )
    _register_python_call(
        state,
        "b3",
        "robo.finish(status='success', summary='Done.')",
        {"_finish": True, "status": "success", "summary": "Done."},
        '{"_finish":true}',
        ended_at_s=21,
    )
    # Child robo.* calls have a Python parent but no direct planner link.
    for name, args in (("move_to", {"xyz": [0.1, 0.2, 0.3]}), ("view_env_state", {})):
        state.register_tool_call(
            planner_id=None,
            origin="program",
            name=name,
            arguments=Payload("rpent.tool_args", args, completeness="complete"),
            status="completed",
            source_ids={"rpent.parent_tool_call_id": move_id},
        )


def _record_python_turn(
    trace: CodexTrace,
    bridge_id: str,
    *,
    prefix: tuple[dict, ...] = (),
    cancelled: bool = False,
) -> None:
    """Link the model's exec call to the Python tool through its runtime cell."""
    model_call_id = f"exec-{bridge_id}"
    cell_id = f"cell-{bridge_id}"
    tool_call_id = f"tool-{bridge_id}"
    record_inference(
        trace,
        f"inf-{bridge_id}",
        MODEL_REQUEST,
        [
            *prefix,
            {
                "type": "custom_tool_call",
                "call_id": model_call_id,
                "name": "exec",
                "input": "python(...)",
            },
        ],
        cancelled=cancelled,
    )
    trace.event(
        "code_cell_started",
        runtime_cell_id=cell_id,
        model_visible_call_id=model_call_id,
    )
    trace.event(
        "tool_call_started",
        tool_call_id=tool_call_id,
        code_mode_runtime_tool_id="tool-1",
        requester={"type": "code_cell", "runtime_cell_id": cell_id},
        kind={"type": "mcp", "server": "rpent"},
        summary={"type": "generic", "label": "python"},
        invocation_payload=None,
    )
    trace.event(
        "mcp_tool_call_correlation_assigned",
        thread_id=None,
        tool_call_id=tool_call_id,
        mcp_call_id=bridge_id,
    )


def _record_wait(trace: CodexTrace) -> None:
    """Record an internal wait while the first Python call is still running."""
    record_inference(
        trace,
        "inf-wait",
        MODEL_REQUEST,
        [{"type": "function_call", "call_id": "cw", "name": "wait", "arguments": "{}"}],
    )
    trace.event(
        "tool_call_started",
        tool_call_id="wt-1",
        model_visible_call_id="cw",
        kind={"type": "other", "name": "wait"},
        summary={"type": "generic", "label": "wait"},
        invocation_payload=trace.payload(
            "tool_invocation",
            {"tool_name": "wait", "tool_namespace": None, "payload": {}},
        ),
    )
    trace.event(
        "tool_call_ended",
        tool_call_id="wt-1",
        status="completed",
        result_payload=trace.payload("tool_result", {"text": "done"}),
    )


def _record_codex_episode(root: Path, *, policy_mode: str = "code") -> Path:
    """Record a Codex episode via start_planner_task + import_codex_trace."""
    state = EnvState(root)
    start_planner_task(
        state,
        instruction=INSTRUCTION,
        system_prompt=SYSTEM_PROMPT,
        config={
            "arguments": {
                "planner": "codex",
                "policy_mode": policy_mode,
                "model": MODEL_REQUEST["model"],
            },
            "run": {},
        },
        tools=(PYTHON_TOOL,),
    )

    _register_episode_calls(state)
    trace = make_trace(root / "native" / "bundle", schema_version=3)
    record_inference(
        trace,
        "inf-probe",
        MODEL_REQUEST,
        [
            {
                "type": "custom_tool_call",
                "call_id": "c0",
                "name": "exec",
                "input": "text(ALL_TOOLS)",
            }
        ],
    )
    _record_python_turn(trace, "b1")
    _record_wait(trace)
    _record_python_turn(
        trace,
        "b2",
        prefix=(
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Plan"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Moving to the bottle."}],
            },
        ),
    )
    _record_python_turn(trace, "b3", cancelled=True)
    import_codex_trace(state, trace.root)
    state.end_task(
        status="completed",
        stop_reason="finish",
        result=Payload(
            "rpent.task_result",
            {"environment_success": True},
            format_version="1",
            completeness="complete",
        ),
    )
    return state.save_planner_trajectory()


@pytest.fixture
def codex_trajectory(tmp_path):
    return _record_codex_episode(tmp_path / "run")


@pytest.fixture
def codex_records(codex_trajectory):
    """Return the task and mutable planner records from a captured episode."""
    task = json.loads((codex_trajectory / "task.json").read_text())["task"]
    return task, list(iter_jsonl(codex_trajectory / "planners.jsonl"))


def _write_planners(root: Path, planners: list[dict]) -> None:
    (root / "planners.jsonl").write_text(
        "".join(json.dumps(turn) + "\n" for turn in planners), encoding="utf-8"
    )


def _outcomes(task: dict, planners: list[dict]) -> list[tuple[str, str | None]]:
    """Keep just the turn ID and any exclusion reason in replay order."""
    return [
        (turn["turn_id"], turn["reason"])
        if isinstance(turn, dict)
        else (turn.sample.turn_id, None)
        for turn in iter_codex_code_turns(task, planners)
    ]


def test_codex_export_keeps_python_targets_and_cancelled_finish(
    tmp_path, codex_trajectory
):
    """One sample per model turn, including a script with two robot calls."""
    output = tmp_path / "dataset"
    report = export_vlm_samples(codex_trajectory, output)
    assert report["context_window"] is None
    assert report["compacted_sample_count"] == report["dropped_turn_sample_count"] == 0
    assert report["over_window_sample_count"] == 0
    assert report["turn_count"] == 5
    assert report["sample_count"] == 3
    assert report["image_count"] == 1
    assert [(e["turn_id"], e["reason"]) for e in report["excluded"]] == [
        ("P1", "internal_turn"),
        ("P3", "internal_turn"),
    ]

    rows = list(iter_jsonl(output / "samples.jsonl"))
    assert [row["turn_id"] for row in rows] == ["P2", "P4", "P5"]
    codes = [
        "print(robo.view_env_state())",
        MOVE_CODE,
        "robo.finish(status='success', summary='Done.')",
    ]
    for i, (row, code) in enumerate(zip(rows, codes, strict=True), 1):
        assert row["metadata"] == {
            "backend": "codex",
            "model": {"provider": "codex", "name": "gpt-6-astra"},
            "dropped_turns": False,
        }
        assert row["target"]["tool_calls"] == [
            {"id": f"T{i}", "name": "python", "arguments": {"code": code}}
        ]
        assert [m["role"] for m in row["messages"]] == ["system", "user"] + [
            "assistant",
            "tool",
        ] * (i - 1)

    # P4 sees P2's images and retains commentary without the reasoning item.
    feedback = rows[1]["messages"][-1]
    assert feedback["tool_call_id"] == "T1"
    assert [part["type"] for part in feedback["content"]] == ["text", "image", "image"]
    assert (output / feedback["content"][1]["path"]).read_bytes() == PNG
    assert rows[1]["target"]["content"] == [
        {"type": "text", "text": "Moving to the bottle."}
    ]


def test_codex_replay_yields_before_reading_the_next_turn(codex_records):
    task, records = codex_records
    planners = iter(records)
    turns = iter_codex_code_turns(task, planners)
    assert next(turns)["reason"] == "internal_turn"
    assert next(turns).sample.turn_id == "P2"
    assert next(planners)["planner_id"] == "P3"


def test_codex_export_continues_after_rejected_python_arguments(
    tmp_path, codex_trajectory, codex_records
):
    """Argument rejection has feedback but no execution timestamps."""
    _, planners = codex_records
    rejected = planners[1]["tool_calls"][0]
    rejected.update(
        status="not_executed", started_at=None, ended_at=None, raw_result=None
    )
    rejected["arguments"]["data"] = {"script": "print(1)"}
    feedback = [{"type": "text", "text": "bad arguments for python: code is required"}]
    rejected["feedback"]["data"] = {"content": feedback, "isError": True}
    planners[3]["tool_calls"][0]["arguments"]["data"] = {"code": "print(1)"}
    _write_planners(codex_trajectory, planners)

    output = tmp_path / "dataset"
    report = export_vlm_samples(codex_trajectory, output)
    assert report["sample_count"] == 3
    assert [(e["turn_id"], e["reason"]) for e in report["excluded"]] == [
        ("P1", "internal_turn"),
        ("P3", "internal_turn"),
    ]
    rows = list(iter_jsonl(output / "samples.jsonl"))
    assert [row["turn_id"] for row in rows] == ["P2", "P4", "P5"]
    assert rows[0]["target"]["tool_calls"][0]["arguments"] == {"script": "print(1)"}
    assert rows[1]["target"]["tool_calls"][0]["arguments"] == {"code": "print(1)"}
    assert rows[1]["messages"][-2:] == [
        rows[0]["target"],
        {
            "role": "tool",
            "tool_call_id": rejected["tool_call_id"],
            "tool_calls": [],
            "content": feedback,
        },
    ]


@pytest.mark.parametrize(
    ("end", "reason"),
    [
        ("1970-01-01T00:00:12.000999+00:00", None),
        ("1970-01-01T00:00:12.001000+00:00", "invalid_turn"),
        (None, "invalid_turn"),
    ],
)
def test_codex_checks_feedback_before_the_next_rpent_request(
    codex_records, end, reason
):
    """P3 waits at 8s. P4 requests at 12s, before its tool starts at 15s."""
    task, planners = codex_records
    planners[1]["tool_calls"][0]["ended_at"] = end
    planners[3]["tool_calls"][0]["started_at"] = "1970-01-01T00:00:15+00:00"
    assert _outcomes(task, planners) == [
        ("P1", "internal_turn"),
        ("P2", None),
        ("P3", "internal_turn"),
        ("P4", reason),
        ("P5", reason),
    ]


def test_codex_rejects_unknown_request_time_after_a_tool_result(codex_records):
    task, planners = codex_records
    planners[3]["started_at"] = None
    first, rejected = iter_codex_code_turns(task, [planners[1], planners[3]])
    assert first.sample.turn_id == "P2"
    assert rejected["reason"] == "invalid_turn"
    assert "planner.started_at" in rejected["detail"]


@pytest.mark.parametrize(
    "same_cell", [True, False], ids=["same-cell", "overlapping-cells"]
)
def test_codex_checks_cell_identity_and_latest_tool_completion(
    codex_records, same_cell
):
    """A second call in one cell invalidates P2. A late result in a separate cell invalidates P4."""
    task, planners = codex_records
    first, following = planners[1], planners[3]
    extra = deepcopy(first["tool_calls"][0])
    extra["tool_call_id"] = "T-extra"
    if not same_cell:
        extra["source_ids"]["codex.runtime_cell_id"] = "another-cell"
        extra["ended_at"] = "1970-01-01T00:00:14+00:00"
    first["tool_calls"].insert(0, extra)
    assert _outcomes(task, [first, following]) == [
        ("P2", "invalid_turn" if same_cell else None),
        ("P4", "invalid_turn"),
    ]


@pytest.mark.parametrize("field", ["rollout_id", "thread_id", "codex_turn_id"])
@pytest.mark.parametrize("missing", [False, True], ids=["changed", "missing"])
def test_codex_replay_stops_at_uncertain_conversation_boundary(
    codex_records, field, missing
):
    task, planners = codex_records
    ids = planners[3]["source_ids"]
    if missing:
        del ids[f"codex.{field}"]
    else:
        ids[f"codex.{field}"] = "other"
    assert _outcomes(task, planners[1:]) == [
        ("P2", None),
        ("P3", "internal_turn"),
        ("P4", "invalid_turn"),
        ("P5", "invalid_turn"),
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tool_calls", {}),
        ("tool_calls", None),
        ("tool_calls", [{"name": "python", "source_ids": ["bad"]}]),
        ("source_ids", []),
        ("request", ["bad"]),
        ("request", {"data": ["bad"]}),
        ("response", ["bad"]),
        ("response", {"data": ["bad"]}),
    ],
)
def test_codex_malformed_records_break_history(codex_records, field, value):
    task, planners = codex_records
    planners[3][field] = value
    assert _outcomes(task, planners[3:]) == [
        ("P4", "invalid_turn"),
        ("P5", "invalid_turn"),
    ]


def test_bad_codex_record_only_breaks_its_own_history(tmp_path):
    """A null tool call rejects P4 and P5 but allows the next episode to export."""
    jobs = tmp_path / "jobs"
    root = _record_codex_episode(jobs / "a")
    _record_codex_episode(jobs / "b")
    planners = list(iter_jsonl(root / "planners.jsonl"))
    planners[3]["tool_calls"] = [None]
    _write_planners(root, planners)
    output = tmp_path / "dataset"
    report = export_vlm_samples(jobs, output)
    assert [row["turn_id"] for row in iter_jsonl(output / "samples.jsonl")] == [
        "P2",
        "P2",
        "P4",
        "P5",
    ]
    assert [
        e["turn_id"] for e in report["excluded"] if e["reason"] == "invalid_turn"
    ] == ["P4", "P5"]


def test_bad_codex_finish_payload_cannot_bypass_response_checks(codex_records):
    task, planners = codex_records
    planners[-1]["tool_calls"][0]["raw_result"]["data"] = ["invalid"]
    assert _outcomes(task, planners[-2:]) == [("P4", None), ("P5", "invalid_turn")]


def test_codex_replay_rejects_mixed_backends_before_writing(
    tmp_path, codex_trajectory, codex_records
):
    _, turns = codex_records
    turns[-1]["backend"] = "claude_code"
    _write_planners(codex_trajectory, turns)
    report = export_vlm_samples(codex_trajectory, tmp_path / "dataset")
    assert report["sample_count"] == 0
    assert report["skipped_backend_counts"] == {"codex": 4, "claude_code": 1}


def test_codex_tools_mode_is_skipped_as_unsupported_backend(tmp_path):
    trajectory = _record_codex_episode(tmp_path / "run", policy_mode="tools")
    report = export_vlm_samples(trajectory, tmp_path / "dataset")
    assert report["sample_count"] == 0
    assert report["skipped_backend_counts"] == {"codex": 5}
    assert report["excluded_turn_counts"]["unsupported_backend"] == 5


@pytest.mark.parametrize("index", [0, 3], ids=["internal", "linked-tool"])
@pytest.mark.parametrize("missing", [False, True], ids=["partial", "missing"])
def test_codex_incomplete_response_stops_replay(codex_records, index, missing):
    task, planners = codex_records
    turn = planners[index]
    if missing:
        turn["response"] = None
    else:
        turn["response"]["completeness"] = "partial"
    rejected, following = iter_codex_code_turns(task, planners[index : index + 2])
    assert rejected["reason"] == "incomplete_response"
    assert "partial" in rejected["detail"]
    assert following["reason"] == "invalid_turn"


def test_codex_replay_requires_a_system_prompt(codex_records):
    task, planners = codex_records
    del task["config"]["data"]["system_prompt"]
    assert _outcomes(task, planners[1:2]) == [("P2", "invalid_turn")]


def test_codex_cancellation_without_finish_breaks_history(codex_records):
    task, planners = codex_records
    planners[1]["status"] = "cancelled"
    assert _outcomes(task, [planners[1], planners[3]]) == [
        ("P2", "incomplete_response"),
        ("P4", "invalid_turn"),
    ]


def test_codex_failed_request_without_tools_allows_retry(codex_records):
    task, planners = codex_records
    planners[0].update(status="failed", response=None)
    assert _outcomes(task, planners[:2]) == [
        ("P1", "incomplete_response"),
        ("P2", None),
    ]


def test_codex_nonfinite_tool_arguments_break_history(codex_records):
    task, planners = codex_records
    planners[1]["tool_calls"][0]["arguments"]["data"]["bad"] = float("nan")
    assert _outcomes(task, [planners[1], planners[3]]) == [
        ("P2", "invalid_tool_arguments"),
        ("P4", "invalid_turn"),
    ]


def test_codex_missing_feedback_only_invalidates_later_turns(codex_records):
    task, planners = codex_records
    planners[1]["tool_calls"][0]["feedback"] = None
    assert _outcomes(task, [planners[1], planners[3]]) == [
        ("P2", None),
        ("P4", "invalid_turn"),
    ]


@pytest.mark.parametrize("mixed", [False, True], ids=["standalone", "with-python"])
def test_codex_foreign_tool_breaks_history(codex_records, mixed):
    task, planners = codex_records
    python, shell, following = planners[1:4]
    shell["tool_calls"][0]["name"] = "shell_command"
    if mixed:
        python["tool_calls"].extend(shell["tool_calls"])
    turn = python if mixed else shell
    assert _outcomes(task, [turn, following]) == [
        (turn["planner_id"], "invalid_turn"),
        ("P4", "invalid_turn"),
    ]


@pytest.mark.parametrize(
    ("call", "samples", "invalid"),
    [
        ({"name": "wait"}, 3, 0),
        ({"name": "python"}, 0, 5),
        ({"name": "shell_command"}, 0, 5),
        ({"name": "python", "source_ids": ["bad"]}, 0, 5),
    ],
)
def test_codex_unlinked_calls_allow_only_waits_and_children(
    tmp_path, codex_trajectory, call, samples, invalid
):
    with (codex_trajectory / "unlinked_tool_calls.jsonl").open(
        "a", encoding="utf-8"
    ) as file:
        file.write(json.dumps(call) + "\n")
    report = export_vlm_samples(codex_trajectory, tmp_path / "dataset")
    assert report["sample_count"] == samples
    assert report["excluded_turn_counts"]["invalid_turn"] == invalid


def _make_turns(template: dict, n: int, *, code_pad: str = "") -> list[dict]:
    """Build consecutive Python turns with distinct calls and two images each."""
    turns = []
    for idx in range(1, n + 1):
        turn = deepcopy(template)
        turn["planner_id"] = f"P{idx}"
        turn["started_at"] = datetime.fromtimestamp(idx * 2, timezone.utc).isoformat()
        call = turn["tool_calls"][0]
        call["ended_at"] = datetime.fromtimestamp(idx * 2 + 1, timezone.utc).isoformat()
        call["tool_call_id"] = f"T{idx}"
        call["arguments"]["data"] = {"code": f"step_{idx}(){code_pad}"}
        call["feedback"]["data"]["content"][0]["text"] = f"obs_{idx}"
        turns.append(turn)
    return turns


def test_large_window_preserves_the_uncompressed_stream(codex_records):
    task, planners = codex_records
    turns = _make_turns(planners[1], 10)
    original = iter_codex_code_turns(task, turns)
    large = iter_codex_code_turns(task, turns, context_window=100_000)
    for expected, actual in zip(original, large, strict=True):
        assert actual == expected


@pytest.mark.parametrize(
    ("window", "first_compacted", "cleared"),
    [(22_000, 9, (0, 2, 2)), (8_000, 4, (5, 6, 7))],
)
def test_compaction_clears_oldest_results_without_dropping_code(
    codex_records, window, first_compacted, cleared
):
    """Later compaction must leave previously yielded samples intact."""
    task, planners = codex_records
    turns = _make_turns(planners[1], 10)
    results = list(iter_codex_code_turns(task, turns, context_window=window))
    assert [r.sample.turn_id for r in results if r.compacted] == [
        f"P{i}" for i in range(first_compacted, 11)
    ]
    assert all(not r.dropped_turns and not r.over_window for r in results)
    for index, count in enumerate(cleared, start=7):
        history = results[index].sample.messages
        assert len(history) == 2 + 2 * index
        tools = [m for m in history if m.role == "tool"]
        assert [m.tool_call_id for m in tools] == [f"T{i}" for i in range(1, index + 1)]
        assert [m.content for m in tools[:count]] == [
            [{"type": "text", "text": "[tool result cleared]"}]
        ] * count
        for i, feedback in enumerate(tools[count:], count + 1):
            assert len(feedback.content) == 3
            assert feedback.content[0]["text"] == f"obs_{i}"


def test_compaction_drops_complete_turns_and_marks_the_affected_samples(
    tmp_path, codex_trajectory, codex_records
):
    """Long Python code still exceeds the budget after clearing tool results."""
    _, planners = codex_records
    turns = _make_turns(planners[1], 9, code_pad=" # " + "x" * 1200)
    _write_planners(codex_trajectory, turns)
    output = tmp_path / "dataset"
    report = export_vlm_samples(codex_trajectory, output, context_window=4_000)
    rows = list(iter_jsonl(output / "samples.jsonl"))
    flagged = [row["turn_id"] for row in rows if row["metadata"]["dropped_turns"]]
    assert flagged == [f"P{i}" for i in range(4, 10)]
    assert report["dropped_turn_sample_count"] == len(flagged)
    assert report["compacted_sample_count"] == 7

    history = rows[-1]["messages"]
    assert [m["role"] for m in history[:2]] == ["system", "user"]
    assert 4 <= len(history) < 18
    for assistant, feedback in zip(history[2::2], history[3::2], strict=True):
        assert assistant["role"] == "assistant" and feedback["role"] == "tool"
        assert assistant["tool_calls"][0]["id"] == feedback["tool_call_id"]
    assert history[-1]["tool_call_id"] == "T8" and len(history[-1]["content"]) == 3


@pytest.mark.parametrize(
    ("window", "overflow", "dropped"), [(2800, 0, False), (1, 3, True)]
)
def test_compaction_keeps_the_latest_turn_even_above_budget(
    tmp_path, codex_trajectory, window, overflow, dropped
):
    """Crossing the 80% threshold alone does not count as exceeding the window."""
    output = tmp_path / "dataset"
    report = export_vlm_samples(codex_trajectory, output, context_window=window)
    assert json.loads((output / "report.json").read_text()) == report
    assert report["sample_count"] == 3
    assert report["compacted_sample_count"] == 1
    assert report["over_window_sample_count"] == overflow
    assert report["dropped_turn_sample_count"] == int(dropped)
    rows = list(iter_jsonl(output / "samples.jsonl"))
    assert [r["metadata"]["dropped_turns"] for r in rows] == [False, False, dropped]
    assert rows[-1]["messages"][-1]["tool_call_id"] == "T2"


def test_missing_images_excluded_from_all_compaction_counts(
    tmp_path, codex_trajectory, codex_records
):
    """Only P5 loses turns. Its input needs the image from P4."""
    _, planners = codex_records
    image = planners[3]["tool_calls"][0]["feedback"]["data"]["content"][1]
    image["data"]["path"] = "artifacts/missing.bin"
    _write_planners(codex_trajectory, planners)
    report = export_vlm_samples(
        codex_trajectory, tmp_path / "dataset", context_window=1
    )
    assert report["excluded_turn_counts"]["missing_images"] == 1
    assert report["sample_count"] == report["over_window_sample_count"] == 2
    assert report["compacted_sample_count"] == report["dropped_turn_sample_count"] == 0


@pytest.mark.parametrize("bad", [0, -1, True])
def test_invalid_context_window_rejected_before_export(
    tmp_path, codex_trajectory, codex_records, bad
):
    task, planners = codex_records
    with pytest.raises(ValueError, match="context_window"):
        next(iter_codex_code_turns(task, planners, context_window=bad))
    with pytest.raises(ValueError, match="context_window"):
        export_vlm_samples(codex_trajectory, tmp_path / "dataset", context_window=bad)


def test_codex_vlm_cli_exports_without_lerobot_or_pydantic_ai(
    tmp_path, codex_trajectory
):
    """Exercise CLI startup and Codex VLM export with lerobot and pydantic_ai absent."""
    output = tmp_path / "dataset"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['lerobot'] = None\n"
            "sys.modules['pydantic_ai'] = None\n"
            "from rpent.cli.flywheel import main\n"
            "sys.exit(main())",
            "--vlm",
            "--context-window",
            "65536",
            "--input-root",
            str(codex_trajectory),
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    report = json.loads((output / "report.json").read_text())
    assert report["context_window"] == 65536
    assert [row["turn_id"] for row in iter_jsonl(output / "samples.jsonl")] == [
        "P2",
        "P4",
        "P5",
    ]


def test_is_codex_code_episode_returns_false_for_stateless_context_strategy() -> None:
    from components.tools.flywheel.vlm_codex import is_codex_code_episode

    planners = [{"backend": "codex"}]

    def _task(strategy: str | None) -> dict:
        args: dict[str, object] = {"policy_mode": "code"}
        if strategy is not None:
            args["context_strategy"] = strategy
        return {"config": {"data": {"arguments": args}}}

    assert is_codex_code_episode(_task("reconstructed_history"), planners) is False
    assert is_codex_code_episode(_task(" reconstructed_history "), planners) is False
    assert is_codex_code_episode(_task("default"), planners) is True
    assert is_codex_code_episode(_task(" default "), planners) is True
    assert is_codex_code_episode(_task(None), planners) is True


def test_is_codex_code_episode_excludes_codex_lento_single_and_multi_turn() -> None:
    from components.tools.flywheel.vlm_codex import is_codex_code_episode

    lento_task = {
        "config": {
            "data": {"arguments": {"planner": "codex_lento", "policy_mode": "code"}}
        }
    }
    codex_task = {
        "config": {"data": {"arguments": {"planner": "codex", "policy_mode": "code"}}}
    }

    # Single-turn and multi-turn codex_lento episodes are excluded by both
    # arguments["planner"] and planner["backend"].
    assert is_codex_code_episode(lento_task, [{"backend": "codex_lento"}]) is False
    assert (
        is_codex_code_episode(
            lento_task,
            [{"backend": "codex_lento"}, {"backend": "codex_lento"}],
        )
        is False
    )
    assert is_codex_code_episode(lento_task, [{"backend": "codex"}]) is False
    assert (
        is_codex_code_episode(
            lento_task,
            [{"backend": "codex"}, {"backend": "codex"}],
        )
        is False
    )
    assert is_codex_code_episode(codex_task, [{"backend": "codex_lento"}]) is False
    assert (
        is_codex_code_episode(
            codex_task,
            [{"backend": "codex"}, {"backend": "codex_lento"}],
        )
        is False
    )
    assert is_codex_code_episode(codex_task, [{"backend": "codex"}]) is True
    assert (
        is_codex_code_episode(
            codex_task,
            [{"backend": "codex"}, {"backend": "codex"}],
        )
        is True
    )
