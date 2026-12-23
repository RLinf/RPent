# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Tool text, evidence protection and truncated observations."""

from __future__ import annotations

import copy
import json

from .skim_support import _exec_pair, _history, _projection, _snapshot
from .skim_support import session as session


def test_exec_wrappers_and_live_evidence(session):
    request = _history("custom_tool_call")
    evidence = [
        "Tool name: grasp\nParameters: object",
        "declare const tools: { grab(): Promise<void> }",
        '{"success":false}',
        "Script running with cell ID 42",
        "Error: execution failed",
    ]
    for k, value in enumerate(evidence):
        request["input"][4:4] = _exec_pair(f"exec_{k}", "read()", value)
    blocks = request["input"][-1]["output"]
    blocks[0]["text"] = (
        "Script completed\nWall time 0.3 seconds\nOutput:\n" + blocks[0]["text"]
    )
    result = session.compact_request(request)
    actual = [x.get("output") for x in result["input"]]
    assert all(value in actual for value in evidence)
    assert json.loads(actual[-1][0]["text"])["step"] == 7
    assert session.last_stats["text"]["candidates"] == 6


def test_localization_evidence_and_shared_tool_names(session):
    request = _history()
    payload = _projection()
    for k, name in enumerate(("exec", "mcp__rpent__other__back_project")):
        kind = "custom_tool_call" if k == 0 else "function_call"
        request["input"][5:5] = [
            {"type": kind, "call_id": name, "name": name},
            {"type": kind + "_output", "call_id": name, "output": json.dumps(payload)},
        ]
    items = session.compact_request(request)["input"]
    assert request["input"][4] in items
    assert all(x in items for x in request["input"][5:9])


def test_tool_history_before_first_snapshot_and_followup_query(session, monkeypatch):
    request = _history("custom_tool_call")
    queries = []
    monkeypatch.setattr(
        session.features, "similarity", lambda text, query: queries.append(query) or 1.0
    )
    for item in request["input"]:
        if isinstance(item.get("output"), list):
            item["output"] = (
                "Script completed\nWall time 0.1 seconds\nOutput:\nprevious search result"
            )
            item["output"] = item["output"] + item["call_id"]
    recent = {
        "role": "user",
        "content": [{"type": "input_text", "text": "use the blue cup"}],
    }
    request["input"].append(recent)
    result = session.compact_request(request)
    assert result["input"][-1] == recent
    assert "use the blue cup" in queries
    assert session.last_stats["text"]["candidates"] > session.last_stats["text"]["kept"]
    assert "previous search result7" in str(result)
    assert "previous search result0" not in str(result)


def test_terminal_instruction_and_wait_receipt_survive(session):
    request = _history("custom_tool_call")
    request["input"][5]["name"] = "wait"
    request["input"][5]["input"] = '{"cell_id":"42"}'
    request["input"][-1]["output"][0]["text"] = json.dumps(
        _snapshot(7, terminated=True, next_action="Call finish")
    )
    items = session.compact_request(request)["input"]
    assert json.loads(items[-1]["output"][0]["text"])["next_action"] == "Call finish"
    assert "Wait completed" in str(
        next(i["output"] for i in items if i.get("call_id") == "0" and "output" in i)
    )
    assert [i["type"] for i in items if i.get("call_id") == "0"] == [
        "custom_tool_call",
        "custom_tool_call_output",
    ]


def test_recover_failed_pick_from_truncated_image(session):
    request = _history("custom_tool_call")
    failed = _snapshot(
        1,
        log={
            "command": {"action": "pi0_pick"},
            "result": {"success": False, "peak_lift_m": 0.01},
        },
    )
    wire = json.dumps(
        {
            "content": [
                {"type": "text", "text": json.dumps(failed)},
                {"type": "image", "data": "AAAAcutBBBB", "mimeType": "image/png"},
            ],
            "isError": False,
        },
        separators=(",", ":"),
    )
    head, tail = wire.rsplit("cut", 1)
    parts = [
        "Warning: truncated output (original token count: 200)\nTotal output lines: 1\n\n"
        + head
        + "…100 tokens truncated…",
        "[Code Mode session output limit reached: omitted 100 text bytes]",
        tail,
    ]
    request["input"][4:4] = _exec_pair(
        "pick",
        "text(await tools.mcp__rpent__pi0_pick())",
        [{"type": "input_text", "text": p} for p in parts],
    )
    original = copy.deepcopy(request)
    result = session.compact_request(request)
    assert request == original
    blocks = next(
        i["output"]
        for i in result["input"]
        if i.get("call_id") == "pick" and "output" in i
    )
    assert len(blocks) == 1 and json.loads(blocks[0]["text"]) == failed
    from rpent.planner.context.skim.text import truncated_observation

    for i in range(3):
        invalid = copy.deepcopy(request["input"][5]["output"])
        invalid[i]["text"] = "unknown"
        assert truncated_observation(invalid) is None


def test_mixed_read_preserves_experience_and_failure_only(session):
    request = _history("custom_tool_call")
    blocks = [
        {"type": "input_text", "text": text}
        for text in (
            "# Grasping\nClose the gripper before lifting.",
            json.dumps({"path": "MEMORY.md", "content": "index"}),
            json.dumps(
                {**_projection(), "results": [{"ok": False, "error": "no depth"}]}
            ),
            json.dumps(_projection()),
        )
    ]
    request["input"][4:4] = _exec_pair(
        "mixed",
        "tools.mcp__rpent__read_text_file(); tools.mcp__rpent__back_project()",
        blocks,
    )
    result = session.compact_request(request)
    assert result["input"][5]["output"] == blocks[:3]
