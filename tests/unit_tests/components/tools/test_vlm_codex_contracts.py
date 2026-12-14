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
from components.tools.flywheel.vlm_codex import (
    codex_code_episode_to_samples,
    iter_codex_code_turns,
)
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


def _register_episode_calls(state: EnvState, *, add_unlinked_python: bool) -> None:
    """Capture the executed Python calls and one nested robot call."""
    first_python_id = _register_python_call(
        state,
        "b1",
        "print(robo.view_env_state())",
        {"finished": False},
        '{"step":0}',
        ended_at_s=10,
        images=2,
    )
    _register_python_call(
        state,
        "b2",
        "print(robo.move_to(xyz=[0.1, 0.2, 0.3]))",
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
    state.register_tool_call(
        planner_id=None,
        origin="program",
        name="view_env_state",
        arguments=Payload("rpent.tool_args", {}, completeness="complete"),
        status="completed",
        source_ids={"rpent.parent_tool_call_id": first_python_id},
    )
    if add_unlinked_python:
        _register_python_call(
            state,
            "b-unlinked",
            "print(robo.view_env_state())",
            {"finished": False},
            '{"step":2}',
            ended_at_s=22,
        )


def _record_python_turn(
    trace: CodexTrace,
    bridge_id: str,
    *,
    turn: str = "turn-1",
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
        turn=turn,
        cancelled=cancelled,
    )
    trace.event(
        "code_cell_started",
        codex_turn_id=turn,
        runtime_cell_id=cell_id,
        model_visible_call_id=model_call_id,
    )
    trace.event(
        "tool_call_started",
        codex_turn_id=turn,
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


def _record_codex_episode(
    root: Path,
    *,
    policy_mode: str = "code",
    add_unlinked_python: bool = False,
    followup_turn_id: str | None = None,
) -> Path:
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

    _register_episode_calls(state, add_unlinked_python=add_unlinked_python)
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
    turn = followup_turn_id or "turn-1"
    _record_python_turn(
        trace,
        "b2",
        turn=turn,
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
    _record_python_turn(trace, "b3", turn=turn, cancelled=True)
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


def test_export_codex_code_episode_replays_history_and_keeps_cancelled_finish(tmp_path):
    """Export clean multi-turn samples, skipping internal turns and keeping cancelled finish."""
    trajectory = _record_codex_episode(tmp_path / "run")
    assert (trajectory / "unlinked_tool_calls.jsonl").is_file()
    out = tmp_path / "dataset"

    report = export_vlm_samples(trajectory, out)

    assert report["context_window"] is None
    assert (
        report["compacted_sample_count"],
        report["dropped_turn_sample_count"],
        report["over_window_sample_count"],
    ) == (0, 0, 0)
    assert (report["turn_count"], report["sample_count"], report["image_count"]) == (
        5,
        3,
        1,
    )
    assert [(item["turn_id"], item["reason"]) for item in report["excluded"]] == [
        ("P1", "internal_turn"),
        ("P3", "internal_turn"),
    ]
    rows = [
        json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()
    ]
    assert [row["turn_id"] for row in rows] == ["P2", "P4", "P5"]
    assert all(
        row["metadata"]
        == {
            "backend": "codex",
            "model": {"provider": "codex", "name": "gpt-6-astra"},
            "dropped_turns": False,
        }
        for row in rows
    )
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user"]
    assert rows[0]["target"]["tool_calls"] == [
        {
            "id": "T1",
            "name": "python",
            "arguments": {"code": "print(robo.view_env_state())"},
        }
    ]

    # P4 receives P2's multimodal tool return and preserves visible commentary without reasoning.
    tool_msg = rows[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "T1"
    assert [block["type"] for block in tool_msg["content"]] == [
        "text",
        "image",
        "image",
    ]
    assert (out / tool_msg["content"][1]["path"]).read_bytes() == PNG
    assert rows[1]["target"]["content"] == [
        {"type": "text", "text": "Moving to the bottle."}
    ]

    # P5 (cancelled on accepted finish interruption) keeps full history and finish code.
    assert [m["role"] for m in rows[2]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert rows[2]["target"]["tool_calls"] == [
        {
            "id": "T3",
            "name": "python",
            "arguments": {"code": "robo.finish(status='success', summary='Done.')"},
        }
    ]


def test_codex_replay_yields_before_reading_the_next_turn(tmp_path):
    """The first sample needs no later model response or tool feedback."""
    root = _record_codex_episode(tmp_path / "run")
    task = json.loads((root / "task.json").read_text())["task"]
    planners = iter_jsonl(root / "planners.jsonl")
    turns = iter_codex_code_turns(task, planners)
    assert next(turns)["reason"] == "internal_turn"
    first = next(turns).sample
    assert first.turn_id == "P2"
    assert [m.role for m in first.messages] == ["system", "user"]
    assert next(planners)["planner_id"] == "P3"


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


@pytest.mark.parametrize(
    ("end", "keep"),
    [
        ("1970-01-01T00:00:10+00:00", True),
        ("1970-01-01T00:00:12.000999+00:00", True),
        ("1970-01-01T00:00:12.001000+00:00", False),
        ("1970-01-01T00:00:14+00:00", False),
        (None, False),
    ],
)
def test_codex_checks_feedback_before_the_next_rpent_request(codex_records, end, keep):
    """P3 waits at 8s. P4 requests at 12s, before its tool starts at 15s."""
    task, planners = codex_records
    planners[1]["tool_calls"][0]["ended_at"] = end
    planners[3]["tool_calls"][0]["started_at"] = "1970-01-01T00:00:15+00:00"
    result = codex_code_episode_to_samples(task, planners)
    expected = ["P2", "P4", "P5"] if keep else ["P2"]
    assert [sample.turn_id for sample in result.samples] == expected
    assert [
        e["turn_id"] for e in result.excluded if e["reason"] == "internal_turn"
    ] == ["P1", "P3"]
    invalid = [e["turn_id"] for e in result.excluded if e["reason"] == "invalid_turn"]
    assert invalid == ([] if keep else ["P4", "P5"])


def test_codex_checks_the_last_tool_to_finish_across_runtime_cells(codex_records):
    task, planners = codex_records
    first, following = planners[1], planners[3]
    late = deepcopy(first["tool_calls"][0])
    late["tool_call_id"] = "T-late"
    late["source_ids"]["codex.runtime_cell_id"] = "another-cell"
    late["ended_at"] = "1970-01-01T00:00:14+00:00"
    first["tool_calls"].insert(0, late)
    result = codex_code_episode_to_samples(task, [first, following])
    assert [sample.turn_id for sample in result.samples] == ["P2"]
    assert [(e["turn_id"], e["reason"]) for e in result.excluded] == [
        ("P4", "invalid_turn")
    ]


def test_codex_rejects_unknown_request_time_after_a_tool_result(codex_records):
    """A new target needs a known request time before it can use prior feedback."""
    task, planners = codex_records
    planners[3]["started_at"] = None
    result = codex_code_episode_to_samples(task, planners)
    assert [sample.turn_id for sample in result.samples] == ["P2"]
    assert "planner.started_at" in result.excluded[-2]["detail"]


@pytest.mark.parametrize("field", ["rollout_id", "thread_id", "codex_turn_id"])
@pytest.mark.parametrize("missing", [False, True], ids=["changed", "missing"])
def test_codex_replay_stops_at_uncertain_conversation_boundary(
    codex_records, field, missing
):
    """A reused turn ID cannot join a different thread or rollout."""
    task, planners = codex_records
    ids = planners[3]["source_ids"]
    if missing:
        del ids[f"codex.{field}"]
    else:
        ids[f"codex.{field}"] = "other"
    result = codex_code_episode_to_samples(task, planners)
    assert [sample.turn_id for sample in result.samples] == ["P2"]
    assert [(e["turn_id"], e["reason"]) for e in result.excluded[-2:]] == [
        ("P4", "invalid_turn"),
        ("P5", "invalid_turn"),
    ]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        pytest.param(("tool_calls",), [None], id="null-call"),
        pytest.param(("tool_calls",), {}, id="non-list-calls"),
        pytest.param(("tool_calls",), None, id="null-calls"),
        pytest.param(("tool_calls", 0, "source_ids"), ["invalid"], id="call-ids"),
        pytest.param(("source_ids",), [], id="planner-ids"),
        pytest.param(("request",), ["invalid"], id="request"),
        pytest.param(("request", "data"), ["invalid"], id="request-data"),
        pytest.param(("response",), ["invalid"], id="response"),
        pytest.param(("response", "data"), ["invalid"], id="response-data"),
    ],
)
def test_bad_codex_record_only_breaks_its_own_history(tmp_path, path, value):
    """Malformed P4 must not discard another episode or permit P5 to replay."""
    jobs = tmp_path / "jobs"
    _record_codex_episode(jobs / "a")
    root = _record_codex_episode(jobs / "b")
    planners = list(iter_jsonl(root / "planners.jsonl"))
    record = planners[3]
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = value
    _write_planners(root, planners)

    output = tmp_path / "dataset"
    report = export_vlm_samples(jobs, output)
    assert [row["turn_id"] for row in iter_jsonl(output / "samples.jsonl")] == [
        "P2",
        "P4",
        "P5",
        "P2",
    ]
    assert [(e["turn_id"], e["reason"]) for e in report["excluded"][-2:]] == [
        ("P4", "invalid_turn"),
        ("P5", "invalid_turn"),
    ]


def test_bad_codex_finish_payload_cannot_bypass_response_checks(codex_records):
    """A cancelled final turn requires a valid accepted finish result."""
    task, planners = codex_records
    planners[-1]["tool_calls"][0]["raw_result"]["data"] = ["invalid"]
    result = codex_code_episode_to_samples(task, planners)
    assert [sample.turn_id for sample in result.samples] == ["P2", "P4"]
    assert result.excluded[-1]["reason"] == "invalid_turn"


def test_bad_codex_unlinked_call_ids_reject_only_the_episode(codex_records):
    """An unlinked call with malformed IDs cannot be identified as a child."""
    task, planners = codex_records
    result = codex_code_episode_to_samples(
        task, planners, unlinked_tool_calls=[{"name": "python", "source_ids": ["bad"]}]
    )
    assert result.samples == []
    assert [e["reason"] for e in result.excluded] == ["invalid_turn"] * len(planners)


def test_codex_replay_rejects_mixed_backends_before_writing(
    tmp_path, codex_trajectory, codex_records
):
    """A later backend change disqualifies the whole episode for Codex replay."""
    _, turns = codex_records
    turns[-1]["backend"] = "claude_code"
    _write_planners(codex_trajectory, turns)
    report = export_vlm_samples(codex_trajectory, tmp_path / "dataset")
    assert report["sample_count"] == 0
    assert report["skipped_backend_counts"] == {"codex": 4, "claude_code": 1}


def test_codex_tools_mode_is_skipped_as_unsupported_backend(tmp_path):
    """Codex episodes outside code-policy mode stay unsupported."""
    trajectory = _record_codex_episode(tmp_path / "run", policy_mode="tools")
    report = export_vlm_samples(trajectory, tmp_path / "dataset")

    assert report["sample_count"] == 0
    assert report["skipped_backend_counts"] == {"codex": 5}
    assert report["excluded_turn_counts"]["unsupported_backend"] == 5


@pytest.mark.parametrize("missing", [False, True], ids=["partial", "missing"])
def test_codex_incomplete_response_with_linked_call_stops_replay(
    tmp_path, codex_trajectory, codex_records, missing
):
    """A linked Python call cannot restore an incomplete model response."""
    _, planners = codex_records
    turn = planners[3]
    assert turn["status"] == "completed" and turn["tool_calls"]
    if missing:
        turn["response"] = None
    else:
        turn["response"]["completeness"] = "partial"
    _write_planners(codex_trajectory, planners)

    report = export_vlm_samples(codex_trajectory, tmp_path / "dataset")
    assert report["sample_count"] == 1
    assert [(e["turn_id"], e["reason"]) for e in report["excluded"]] == [
        ("P1", "internal_turn"),
        ("P3", "internal_turn"),
        ("P4", "incomplete_response"),
        ("P5", "invalid_turn"),
    ]
    assert "partial" in report["excluded"][2]["detail"]


def test_codex_replay_requires_a_system_prompt(codex_records):
    task, planners = codex_records
    del task["config"]["data"]["system_prompt"]
    result = codex_code_episode_to_samples(task, [planners[1]])
    assert result.samples == []
    assert [e["reason"] for e in result.excluded] == ["invalid_turn"]


def test_codex_cancellation_without_finish_breaks_history(codex_records):
    task, planners = codex_records
    planners[1]["status"] = "cancelled"
    result = codex_code_episode_to_samples(task, [planners[1], planners[3]])
    assert result.samples == []
    assert [e["reason"] for e in result.excluded] == [
        "incomplete_response",
        "invalid_turn",
    ]


@pytest.mark.parametrize("missing", [False, True], ids=["partial", "missing"])
def test_codex_incomplete_internal_response_breaks_history(codex_records, missing):
    task, planners = codex_records
    if missing:
        planners[0]["response"] = None
    else:
        planners[0]["response"]["completeness"] = "partial"
    result = codex_code_episode_to_samples(task, planners[:2])
    assert result.samples == []
    assert [e["reason"] for e in result.excluded] == [
        "incomplete_response",
        "invalid_turn",
    ]


def test_codex_failed_request_without_tools_allows_retry(codex_records):
    task, planners = codex_records
    planners[0]["status"] = "failed"
    planners[0]["response"] = None
    result = codex_code_episode_to_samples(task, planners[:2])
    assert [s.turn_id for s in result.samples] == ["P2"]
    assert [e["reason"] for e in result.excluded] == ["incomplete_response"]


def test_codex_nonfinite_tool_arguments_break_history(codex_records):
    task, planners = codex_records
    planners[1]["tool_calls"][0]["arguments"]["data"] = {
        "code": "x",
        "bad": float("nan"),
    }
    result = codex_code_episode_to_samples(task, [planners[1], planners[3]])
    assert result.samples == []
    assert [e["reason"] for e in result.excluded] == [
        "invalid_tool_arguments",
        "invalid_turn",
    ]


def test_codex_missing_feedback_only_invalidates_later_turns(codex_records):
    task, planners = codex_records
    planners[1]["tool_calls"][0]["feedback"] = None
    result = codex_code_episode_to_samples(task, [planners[1], planners[3]])
    assert [s.turn_id for s in result.samples] == ["P2"]
    assert [e["reason"] for e in result.excluded] == ["invalid_turn"]


@pytest.mark.parametrize("mixed", [False, True], ids=["standalone", "with-python"])
def test_codex_foreign_tool_breaks_history(codex_records, mixed):
    task, planners = codex_records
    python, shell, following = planners[1:4]
    shell["tool_calls"][0]["name"] = "shell_command"
    if mixed:
        python["tool_calls"].extend(shell["tool_calls"])
    turns = [python, following] if mixed else [python, shell, following]
    result = codex_code_episode_to_samples(task, turns)
    assert [s.turn_id for s in result.samples] == ([] if mixed else ["P2"])
    assert [e["reason"] for e in result.excluded] == ["invalid_turn", "invalid_turn"]


def test_codex_keeps_multiple_robot_calls_in_one_python_target(codex_records):
    task, planners = codex_records
    turn = planners[1]
    python = turn["tool_calls"][0]
    code = "print(robo.view_env_state())\nrobo.move_to(xyz=[0.1, 0.2, 0.3])"
    python["arguments"]["data"]["code"] = code
    children = [
        {
            "name": name,
            "source_ids": {"rpent.parent_tool_call_id": python["tool_call_id"]},
        }
        for name in ("view_env_state", "move_to")
    ]
    result = codex_code_episode_to_samples(task, [turn], unlinked_tool_calls=children)
    assert result.excluded == []
    (sample,) = result.samples
    assert sample.target.tool_calls == [
        {"id": python["tool_call_id"], "name": "python", "arguments": {"code": code}}
    ]


def test_codex_rejects_multiple_python_calls_in_one_runtime_cell(codex_records):
    task, planners = codex_records
    calls = planners[1]["tool_calls"]
    second = deepcopy(planners[3]["tool_calls"][0])
    second["source_ids"]["codex.runtime_cell_id"] = calls[0]["source_ids"][
        "codex.runtime_cell_id"
    ]
    calls.append(second)
    result = codex_code_episode_to_samples(task, [planners[1], planners[3]])
    assert result.samples == []
    assert [e["reason"] for e in result.excluded] == ["invalid_turn", "invalid_turn"]


def test_codex_unlinked_python_call_invalidates_episode(tmp_path):
    root = _record_codex_episode(tmp_path / "run", add_unlinked_python=True)
    assert (root / "unlinked_tool_calls.jsonl").is_file()
    report = export_vlm_samples(root, tmp_path / "dataset")
    assert report["sample_count"] == 0
    assert report["excluded_turn_counts"]["invalid_turn"] == 5


@pytest.mark.parametrize(
    ("name", "samples", "invalid"), [("shell_command", 0, 5), ("wait", 3, 0)]
)
def test_codex_only_ignores_unlinked_waits_among_model_calls(
    tmp_path, name, samples, invalid
):
    root = _record_codex_episode(tmp_path / "run")
    call = {
        "tool_call_id": f"T-{name}",
        "planner_id": None,
        "origin": "model",
        "name": name,
        "source_ids": {"codex.tool_call_id": f"native-{name}"},
    }
    with (root / "unlinked_tool_calls.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(call) + "\n")
    report = export_vlm_samples(root, tmp_path / "dataset")
    assert report["sample_count"] == samples
    assert report["excluded_turn_counts"]["invalid_turn"] == invalid


def test_codex_followup_turn_stops_replay(tmp_path):
    root = _record_codex_episode(tmp_path / "run", followup_turn_id="turn-2")
    report = export_vlm_samples(root, tmp_path / "dataset")
    assert report["sample_count"] == 1
    assert [(item["turn_id"], item["reason"]) for item in report["excluded"]] == [
        ("P1", "internal_turn"),
        ("P3", "internal_turn"),
        ("P4", "invalid_turn"),
        ("P5", "invalid_turn"),
    ]


def test_codex_counts_only_written_samples_over_the_full_window(tmp_path):
    """Count unavoidable input overflow without changing sample selection."""
    trajectory = _record_codex_episode(tmp_path / "run")
    output = tmp_path / "tiny"
    report = export_vlm_samples(trajectory, output, context_window=1)
    assert report["sample_count"] == report["over_window_sample_count"] == 3
    assert report["dropped_turn_sample_count"] == 1
    assert [
        row["metadata"]["dropped_turns"] for row in iter_jsonl(output / "samples.jsonl")
    ] == [False, False, True]
    assert json.loads((output / "report.json").read_text()) == report

    # P4's two images exceed 80% of 2800 tokens, but its input fits the window.
    report = export_vlm_samples(trajectory, tmp_path / "fits", context_window=2800)
    assert report["compacted_sample_count"] == 1
    assert report["over_window_sample_count"] == 0

    planners = list(iter_jsonl(trajectory / "planners.jsonl"))
    first_call = planners[1]["tool_calls"][0]
    first_call["feedback"]["data"]["content"][1]["data"]["path"] = (
        "artifacts/missing.bin"
    )
    _write_planners(trajectory, planners)
    report = export_vlm_samples(trajectory, tmp_path / "missing", context_window=1)
    assert report["excluded_turn_counts"]["missing_images"] == 1
    assert report["sample_count"] == report["over_window_sample_count"] == 2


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


@pytest.fixture
def image_history(codex_records):
    task, planners = codex_records
    return task, _make_turns(planners[1], 10)


@pytest.fixture
def long_code_history(codex_records):
    """Clearing all but the latest tool result still leaves too much code."""
    task, planners = codex_records
    return task, _make_turns(planners[1], 9, code_pad=" # " + "x" * 1200)


def test_compaction_disabled_or_unnecessary(image_history):
    task, turns = image_history
    full = codex_code_episode_to_samples(task, turns)
    large = codex_code_episode_to_samples(task, turns, context_window=100_000)
    assert full.excluded == [] and len(full.samples) == 10
    assert full == large
    assert full.compacted_turn_ids == frozenset()
    assert full.dropped_turn_ids == frozenset()


def test_compaction_preserves_latest_turn_even_above_budget(image_history):
    task, turns = image_history
    two_turns = codex_code_episode_to_samples(task, turns[:2], context_window=1)
    assert two_turns.compacted_turn_ids == frozenset()
    assert two_turns.dropped_turn_ids == frozenset()
    assert two_turns.over_window_turn_ids == {"P1", "P2"}


def test_compaction_clears_old_tool_results_without_changing_earlier_samples(
    image_history,
):
    task, turns = image_history
    result = codex_code_episode_to_samples(task, turns, context_window=22_000)
    assert result.compacted_turn_ids == frozenset({"P9", "P10"})
    assert result.dropped_turn_ids == frozenset()
    p8_tools = [m for m in result.samples[7].messages if m.role == "tool"]
    assert all(m.content[0]["text"] == f"obs_{i}" for i, m in enumerate(p8_tools, 1))

    p9_msgs = result.samples[8].messages
    p9_tools = [m for m in p9_msgs if m.role == "tool"]
    assert len(p9_msgs) == 18
    assert [m.tool_call_id for m in p9_tools] == [f"T{i}" for i in range(1, 9)]
    assert [m.content for m in p9_tools[:2]] == [
        [{"type": "text", "text": "[tool result cleared]"}],
        [{"type": "text", "text": "[tool result cleared]"}],
    ]
    assert all(len(m.content) == 3 for m in p9_tools[2:])

    p10_tools = [m for m in result.samples[9].messages if m.role == "tool"]
    assert [m.content[0]["text"] for m in p10_tools[:2]] == [
        "[tool result cleared]",
        "[tool result cleared]",
    ]
    assert [m.content[0]["text"] for m in p10_tools[2:]] == [
        f"obs_{i}" for i in range(3, 10)
    ]


def test_compaction_clears_recent_tool_results_before_dropping_code(image_history):
    task, turns = image_history
    tight = codex_code_episode_to_samples(task, turns, context_window=8_000)
    tight_p9_tools = [m for m in tight.samples[8].messages if m.role == "tool"]
    assert len(tight.samples[8].messages) == 18
    assert all(
        m.content == [{"type": "text", "text": "[tool result cleared]"}]
        for m in tight_p9_tools[:6]
    )
    assert [m.content[0]["text"] for m in tight_p9_tools[6:]] == ["obs_7", "obs_8"]
    assert "P9" in tight.compacted_turn_ids
    assert tight.dropped_turn_ids == frozenset()


def test_compaction_drops_complete_turns_and_keeps_the_latest_pair(long_code_history):
    task, turns = long_code_history
    window = codex_code_episode_to_samples(task, turns, context_window=4_000)
    p9_window = window.samples[8].messages
    assert [m.role for m in p9_window[:2]] == ["system", "user"]
    assert 4 <= len(p9_window) < 18
    for assistant, tool_msg in zip(p9_window[2::2], p9_window[3::2], strict=True):
        assert assistant.role == "assistant" and tool_msg.role == "tool"
        assert assistant.tool_calls[0]["id"] == tool_msg.tool_call_id
    assert p9_window[-1].tool_call_id == "T8" and len(p9_window[-1].content) == 3
    assert "P9" in window.dropped_turn_ids
    assert window.dropped_turn_ids <= window.compacted_turn_ids


def test_clearing_tool_results_does_not_mark_dropped_turns(
    tmp_path, codex_trajectory, image_history
):
    _, turns = image_history
    _write_planners(codex_trajectory, turns)
    output = tmp_path / "dataset"
    report = export_vlm_samples(codex_trajectory, output, context_window=22_000)
    assert report["compacted_sample_count"] == 2
    assert report["dropped_turn_sample_count"] == 0
    assert report["over_window_sample_count"] == 0
    assert all(
        not row["metadata"]["dropped_turns"]
        for row in iter_jsonl(output / "samples.jsonl")
    )


def test_compaction_report_matches_samples_with_dropped_turns(
    tmp_path, codex_trajectory, long_code_history
):
    task, turns = long_code_history
    window = codex_code_episode_to_samples(task, turns, context_window=4_000)
    _write_planners(codex_trajectory, turns)
    output = tmp_path / "dataset"
    report = export_vlm_samples(codex_trajectory, output, context_window=4_000)
    flagged = {
        row["turn_id"]
        for row in iter_jsonl(output / "samples.jsonl")
        if row["metadata"]["dropped_turns"]
    }
    assert flagged == window.dropped_turn_ids
    assert report["compacted_sample_count"] == len(window.compacted_turn_ids)
    assert report["dropped_turn_sample_count"] == len(flagged) > 0


def test_missing_images_excluded_from_compaction_counts(
    tmp_path, codex_trajectory, long_code_history
):
    _, turns = long_code_history
    _write_planners(codex_trajectory, turns)
    complete = export_vlm_samples(
        codex_trajectory, tmp_path / "all", context_window=4_000
    )
    image = turns[7]["tool_calls"][0]["feedback"]["data"]["content"][1]
    image["data"]["path"] = "artifacts/missing.bin"
    _write_planners(codex_trajectory, turns)
    missing = export_vlm_samples(
        codex_trajectory, tmp_path / "missing", context_window=4_000
    )
    assert missing["excluded_turn_counts"]["missing_images"] == 1
    for key in ("compacted_sample_count", "dropped_turn_sample_count"):
        assert missing[key] == complete[key] - 1


@pytest.mark.parametrize("bad", [0, -1, True])
def test_invalid_context_window_rejected_before_export(
    tmp_path, codex_trajectory, image_history, bad
):
    task, turns = image_history
    with pytest.raises(ValueError, match="context_window"):
        codex_code_episode_to_samples(task, turns, context_window=bad)
    with pytest.raises(ValueError, match="context_window"):
        export_vlm_samples(codex_trajectory, tmp_path / "dataset", context_window=bad)


def test_codex_vlm_cli_exports_without_lerobot_or_pydantic_ai(tmp_path):
    """Exercise CLI startup and Codex VLM export with lerobot and pydantic_ai absent."""
    trajectory = _record_codex_episode(tmp_path / "run")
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
            str(trajectory),
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    report = json.loads((output / "report.json").read_text())
    assert report["context_window"] == 65536
    rows = [
        json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()
    ]
    assert [row["turn_id"] for row in rows] == ["P2", "P4", "P5"]
