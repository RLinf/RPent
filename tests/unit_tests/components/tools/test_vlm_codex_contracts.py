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
from itertools import count
from pathlib import Path

import pytest

from components.tools.flywheel.export import export_vlm_samples
from components.tools.flywheel.vlm_codex import codex_code_episode_to_samples
from rpent.session import EnvState, Payload
from rpent.session.codex_capture import import_codex_trace
from rpent.session.planner_capture import start_planner_task
from rpent.tools.base import ToolResult, tool
from rpent.utils import logging as logging_module

SYSTEM_PROMPT = "Write Python against robo.* to complete the task."
INSTRUCTION = "Pick the salad dressing and place it in the basket."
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
                "model": "gpt-6-astra",
            },
            "run": {},
        },
        tools=(PYTHON_TOOL,),
    )

    bundle = root / "native" / "bundle"
    (bundle / "payloads").mkdir(parents=True)
    payload_ids, seq = count(1), count(1)

    def write_payload(kind: str, data: dict) -> dict:
        name = f"payload-{next(payload_ids)}"
        rel = f"payloads/{name}.json"
        (bundle / rel).write_text(json.dumps(data), encoding="utf-8")
        return {"raw_payload_id": name, "kind": {"type": kind}, "path": rel}

    def write_event(
        event_type: str,
        *,
        thread_id: str | None = "thread-1",
        codex_turn_id: str = "turn-1",
        **data,
    ) -> None:
        n = next(seq)
        row = {
            "schema_version": 3,
            "seq": n,
            "wall_time_unix_ms": 1000 * n,
            "rollout_id": "rollout-1",
            "thread_id": thread_id,
            "codex_turn_id": codex_turn_id if thread_id is not None else None,
            "payload": {"type": event_type, **data},
        }
        with (bundle / "trace.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")

    def add_mcp_python(
        bridge_id: str, code: str, raw_data: dict, text: str, *, images: int = 0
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
            source_ids={"codex_bridge_mcp_call_id": bridge_id},
        )

    def add_turn(
        call_id: str,
        output_items: list[dict],
        *,
        terminal: str = "inference_completed",
        codex_turn_id: str = "turn-1",
        link: tuple[str, str, str, str] | None = None,
    ) -> None:
        write_event(
            "inference_started",
            codex_turn_id=codex_turn_id,
            inference_call_id=call_id,
            request_payload=write_payload(
                "inference_request", {"model": "gpt-6-astra", "input": []}
            ),
        )
        key = (
            "response_payload"
            if terminal == "inference_completed"
            else "partial_response_payload"
        )
        write_event(
            terminal,
            codex_turn_id=codex_turn_id,
            inference_call_id=call_id,
            response_id=f"resp-{call_id}"
            if terminal == "inference_completed"
            else None,
            **{
                key: write_payload("inference_response", {"output_items": output_items})
            },
        )
        if link is not None:
            cell_id, model_call_id, tool_call_id, bridge_id = link
            write_event(
                "code_cell_started",
                codex_turn_id=codex_turn_id,
                runtime_cell_id=cell_id,
                model_visible_call_id=model_call_id,
            )
            write_event(
                "tool_call_started",
                codex_turn_id=codex_turn_id,
                tool_call_id=tool_call_id,
                model_visible_call_id=None,
                code_mode_runtime_tool_id="tool-1",
                requester={"type": "code_cell", "runtime_cell_id": cell_id},
                kind={"type": "mcp", "server": "rpent"},
                summary={"type": "generic", "label": "python"},
                invocation_payload=None,
            )
            write_event(
                "mcp_tool_call_correlation_assigned",
                thread_id=None,
                tool_call_id=tool_call_id,
                mcp_call_id=bridge_id,
            )

    first_python_id = add_mcp_python(
        "b1",
        "print(robo.view_env_state())",
        {"finished": False},
        '{"step":0}',
        images=2,
    )
    add_mcp_python(
        "b2",
        "print(robo.move_to(xyz=[0.1, 0.2, 0.3]))",
        {"finished": False},
        '{"step":1}',
        images=1,
    )
    add_mcp_python(
        "b3",
        "robo.finish(status='success', summary='Done.')",
        {"_finish": True, "status": "success", "summary": "Done."},
        '{"_finish":true}',
    )
    # Real code-policy runs record child robo.* primitive calls in unlinked_tool_calls.jsonl.
    state.register_tool_call(
        planner_id=None,
        origin="program",
        name="view_env_state",
        arguments=Payload("rpent.tool_args", {}, completeness="complete"),
        status="completed",
        source_ids={"rpent.parent_tool_call_id": first_python_id},
    )
    if add_unlinked_python:
        add_mcp_python(
            "b-unlinked",
            "print(robo.view_env_state())",
            {"finished": False},
            '{"step":2}',
        )

    # P1: harness ALL_TOOLS probe; P2: python + images; P3: internal wait;
    # P4: reasoning (dropped) + commentary (kept) + python; P5: cancelled finish turn.
    add_turn(
        "inf-1",
        [
            {
                "type": "custom_tool_call",
                "call_id": "c0",
                "name": "exec",
                "input": "text(ALL_TOOLS)",
            }
        ],
    )
    add_turn(
        "inf-2",
        [
            {
                "type": "custom_tool_call",
                "call_id": "c1",
                "name": "exec",
                "input": "python(...)",
            }
        ],
        link=("cell-1", "c1", "et-1", "b1"),
    )
    add_turn(
        "inf-3",
        [{"type": "function_call", "call_id": "cw", "name": "wait", "arguments": "{}"}],
    )
    write_event(
        "tool_call_started",
        tool_call_id="wt-1",
        model_visible_call_id="cw",
        code_mode_runtime_tool_id=None,
        requester={"type": "model"},
        kind={"type": "other", "name": "wait"},
        summary={"type": "generic", "label": "wait"},
        invocation_payload=write_payload(
            "tool_invocation",
            {"tool_name": "wait", "tool_namespace": None, "payload": {}},
        ),
    )
    write_event(
        "tool_call_ended",
        tool_call_id="wt-1",
        status="completed",
        result_payload=write_payload("tool_result", {"text": "done"}),
    )
    add_turn(
        "inf-4",
        [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Plan"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Moving to the bottle."}],
            },
            {
                "type": "custom_tool_call",
                "call_id": "c2",
                "name": "exec",
                "input": "python(...)",
            },
        ],
        codex_turn_id=followup_turn_id or "turn-1",
        link=("cell-2", "c2", "et-2", "b2"),
    )
    add_turn(
        "inf-5",
        [
            {
                "type": "custom_tool_call",
                "call_id": "c3",
                "name": "exec",
                "input": "python(...)",
            }
        ],
        terminal="inference_cancelled",
        codex_turn_id=followup_turn_id or "turn-1",
        link=("cell-3", "c3", "et-3", "b3"),
    )

    import_codex_trace(state, bundle)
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
        == {"backend": "codex", "model": {"provider": "codex", "name": "gpt-6-astra"}}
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


def test_codex_tools_mode_is_skipped_as_unsupported_backend(tmp_path):
    """Codex episodes outside code-policy mode stay unsupported."""
    trajectory = _record_codex_episode(tmp_path / "run", policy_mode="tools")
    report = export_vlm_samples(trajectory, tmp_path / "dataset")

    assert report["sample_count"] == 0
    assert report["skipped_backend_counts"] == {"codex": 5}
    assert report["excluded_turn_counts"]["unsupported_backend"] == 5


def test_codex_code_rejects_missing_metadata_non_finish_cancel_and_broken_feedback(
    tmp_path,
):
    """Reject missing task metadata, non-finish cancellations, non-finite args, and broken feedback."""
    trajectory = _record_codex_episode(tmp_path / "run")
    task = json.loads((trajectory / "task.json").read_text())["task"]
    planners = [
        json.loads(line)
        for line in (trajectory / "planners.jsonl").read_text().splitlines()
    ]

    legacy_task = deepcopy(task)
    del legacy_task["config"]["data"]["system_prompt"]
    legacy_samples, legacy_excluded = codex_code_episode_to_samples(
        legacy_task, [planners[1]]
    )
    assert legacy_samples == []
    assert [r["reason"] for r in legacy_excluded] == ["invalid_turn"]

    cancelled_mid = deepcopy(planners[1])
    cancelled_mid["status"] = "cancelled"
    cancel_samples, cancel_excluded = codex_code_episode_to_samples(
        task, [cancelled_mid, planners[3]]
    )
    assert cancel_samples == []
    assert [r["reason"] for r in cancel_excluded] == [
        "incomplete_response",
        "invalid_turn",
    ]

    nan_args = deepcopy(planners[1])
    nan_args["tool_calls"][0]["arguments"]["data"] = {"code": "x", "bad": float("nan")}
    nan_samples, nan_excluded = codex_code_episode_to_samples(
        task, [nan_args, planners[3]]
    )
    assert nan_samples == []
    assert [r["reason"] for r in nan_excluded] == [
        "invalid_tool_arguments",
        "invalid_turn",
    ]

    no_feedback = deepcopy(planners[1])
    no_feedback["tool_calls"][0]["feedback"] = None
    fb_samples, fb_excluded = codex_code_episode_to_samples(
        task, [no_feedback, planners[3]]
    )
    assert [s.turn_id for s in fb_samples] == ["P2"]
    assert [r["reason"] for r in fb_excluded] == ["invalid_turn"]

    shell_only = deepcopy(planners[2])
    shell_only["tool_calls"][0]["name"] = "shell_command"
    shell_samples, shell_excluded = codex_code_episode_to_samples(
        task, [planners[1], shell_only, planners[3]]
    )
    assert [s.turn_id for s in shell_samples] == ["P2"]
    assert [r["reason"] for r in shell_excluded] == ["invalid_turn", "invalid_turn"]

    mixed_turn = deepcopy(planners[1])
    mixed_turn["tool_calls"].append(deepcopy(shell_only["tool_calls"][0]))
    mixed_samples, mixed_excluded = codex_code_episode_to_samples(
        task, [mixed_turn, planners[3]]
    )
    assert mixed_samples == []
    assert [r["reason"] for r in mixed_excluded] == ["invalid_turn", "invalid_turn"]

    multi_cell = deepcopy(planners[1])
    second_call = deepcopy(planners[3]["tool_calls"][0])
    second_call["source_ids"]["codex.runtime_cell_id"] = multi_cell["tool_calls"][0][
        "source_ids"
    ]["codex.runtime_cell_id"]
    multi_cell["tool_calls"].append(second_call)
    multi_samples, multi_excluded = codex_code_episode_to_samples(
        task, [multi_cell, planners[3]]
    )
    assert multi_samples == []
    assert [r["reason"] for r in multi_excluded] == ["invalid_turn", "invalid_turn"]


def test_codex_code_rejects_unlinked_rpent_calls_and_followup_turns(tmp_path):
    """Fail closed when unlinked declared RPent calls or follow-up user turns break replay."""
    unlinked_trajectory = _record_codex_episode(
        tmp_path / "run-unlinked", add_unlinked_python=True
    )
    assert (unlinked_trajectory / "unlinked_tool_calls.jsonl").is_file()
    unlinked_report = export_vlm_samples(
        unlinked_trajectory, tmp_path / "dataset-unlinked"
    )
    assert unlinked_report["sample_count"] == 0
    assert unlinked_report["excluded_turn_counts"]["invalid_turn"] == 5

    followup_trajectory = _record_codex_episode(
        tmp_path / "run-followup", followup_turn_id="turn-2"
    )
    followup_report = export_vlm_samples(
        followup_trajectory, tmp_path / "dataset-followup"
    )
    assert followup_report["sample_count"] == 1
    assert [
        (item["turn_id"], item["reason"]) for item in followup_report["excluded"]
    ] == [
        ("P1", "internal_turn"),
        ("P3", "internal_turn"),
        ("P4", "invalid_turn"),
        ("P5", "invalid_turn"),
    ]


def test_codex_code_compaction_clears_old_tool_results_and_falls_back_to_window(
    tmp_path,
):
    """Compact long Codex code-policy history via tool clearing then sliding window."""
    trajectory = _record_codex_episode(tmp_path / "run")
    task = json.loads((trajectory / "task.json").read_text())["task"]
    template = json.loads((trajectory / "planners.jsonl").read_text().splitlines()[1])

    def make_turns(n: int, *, code_pad: str = "") -> list[dict]:
        turns = []
        for idx in range(1, n + 1):
            turn = deepcopy(template)
            turn["planner_id"] = f"P{idx}"
            call = turn["tool_calls"][0]
            call["tool_call_id"] = f"T{idx}"
            call["arguments"]["data"] = {"code": f"step_{idx}(){code_pad}"}
            call["feedback"]["data"]["content"][0]["text"] = f"obs_{idx}"
            turns.append(turn)
        return turns

    turns = make_turns(10)
    full_samples, full_excluded = codex_code_episode_to_samples(task, turns)
    large_samples, _ = codex_code_episode_to_samples(
        task, turns, context_window=100_000
    )
    assert full_excluded == [] and len(full_samples) == 10
    assert full_samples == large_samples

    # Tier 1 (keep last 6 full tool results): P8 stays uncompacted, P9 clears T1-T2
    # without mutating P8's snapshot, and P10 carries the compacted prefix forward.
    tier1_samples, _ = codex_code_episode_to_samples(task, turns, context_window=22_000)
    p8_tools = [m for m in tier1_samples[7].messages if m.role == "tool"]
    assert all(m.content[0]["text"] == f"obs_{i}" for i, m in enumerate(p8_tools, 1))

    p9_msgs = tier1_samples[8].messages
    p9_tools = [m for m in p9_msgs if m.role == "tool"]
    assert len(p9_msgs) == 18
    assert [m.tool_call_id for m in p9_tools] == [f"T{i}" for i in range(1, 9)]
    assert [m.content for m in p9_tools[:2]] == [
        [{"type": "text", "text": "[tool result cleared]"}],
        [{"type": "text", "text": "[tool result cleared]"}],
    ]
    assert all(len(m.content) == 3 for m in p9_tools[2:])

    p10_tools = [m for m in tier1_samples[9].messages if m.role == "tool"]
    assert [m.content[0]["text"] for m in p10_tools[:2]] == [
        "[tool result cleared]",
        "[tool result cleared]",
    ]
    assert [m.content[0]["text"] for m in p10_tools[2:]] == [
        f"obs_{i}" for i in range(3, 10)
    ]

    # Smaller window progressively clears older tool results beyond 6 while keeping all code.
    tight_samples, _ = codex_code_episode_to_samples(task, turns, context_window=8_000)
    tight_p9_tools = [m for m in tight_samples[8].messages if m.role == "tool"]
    assert len(tight_samples[8].messages) == 18
    assert all(
        m.content == [{"type": "text", "text": "[tool result cleared]"}]
        for m in tight_p9_tools[:6]
    )
    assert [m.content[0]["text"] for m in tight_p9_tools[6:]] == ["obs_7", "obs_8"]

    # Tier 2 fallback drops oldest complete (assistant, tool) pairs when even cleared
    # code history exceeds the budget, keeping [system, user] and the latest turn intact.
    padded_turns = make_turns(9, code_pad=" # " + ("x" * 1200))
    window_samples, _ = codex_code_episode_to_samples(
        task, padded_turns, context_window=4_000
    )
    p9_window = window_samples[8].messages
    assert [m.role for m in p9_window[:2]] == ["system", "user"]
    assert 4 <= len(p9_window) < 18
    for assistant, tool_msg in zip(p9_window[2::2], p9_window[3::2], strict=True):
        assert assistant.role == "assistant" and tool_msg.role == "tool"
        assert assistant.tool_calls[0]["id"] == tool_msg.tool_call_id
    assert p9_window[-1].tool_call_id == "T8" and len(p9_window[-1].content) == 3

    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="context_window"):
            codex_code_episode_to_samples(task, turns, context_window=bad)
        with pytest.raises(ValueError, match="context_window"):
            export_vlm_samples(trajectory, tmp_path / f"bad-{bad}", context_window=bad)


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
