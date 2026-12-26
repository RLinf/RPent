# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Tool text, evidence protection and truncated observations."""

from __future__ import annotations

import base64
import copy
import io
import json

import pytest

from rpent.planner.context.skim.evidence import publish_result
from rpent.planner.context.skim.strategy import SkimSelectionStrategy
from rpent.tools import ToolResult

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


@pytest.mark.parametrize("kind", ["native", "exec", "mcp"])
def test_old_wrist_coordinates_survive_text_selection(session, kind):
    request = _history()
    blocks = []
    pixels = [[285, 430], [680, 430], [480, 220], [480, 645], [490, 445]]
    for pixel in pixels:
        text = json.dumps({**_projection(), "pixel": pixel})
        if kind == "mcp":
            text = json.dumps(
                {"content": [{"type": "text", "text": text}], "isError": False}
            )
        blocks.append({"type": "input_text", "text": text})
    pair = _exec_pair("points", "tools.mcp__rpent__back_project()", blocks)
    if kind == "native":
        pair[0].update(type="function_call", name="mcp__rpent__back_project")
        pair[1]["type"] = "function_call_output"
    request["input"][4:4] = pair
    result = session.compact_request(request)
    output = next(
        i["output"]
        for i in result["input"]
        if i.get("call_id") == "points" and "output" in i
    )
    points = [json.loads(b["text"]) for b in output]
    if kind == "mcp":
        points = [json.loads(p["content"][0]["text"]) for p in points]
    assert [p["pixel"] for p in points] == pixels
    assert all(p["world_xyz"] == [1, 2, 3] for p in points)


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


@pytest.mark.parametrize("suffix", ["image", "projection", "discarded"])
def test_recover_failed_pick_from_truncated_image(session, suffix):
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
    if suffix == "projection":
        tail += "\n" + json.dumps(_projection())
    parts = [
        f"Warning: truncated output (original token count: 200)\nTotal output lines: {1 if suffix == 'image' else 2}\n\n"
        + head
        + "…100 tokens truncated…",
        "[Code Mode session output limit reached: omitted 100 text bytes]",
        tail,
    ]
    if suffix == "discarded":
        parts[1] = (
            "[Code Mode session output limit reached: omitted 100 bytes; "
            "discarded 1 text segments, 0 images, 0 audio items]"
        )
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
    assert len(blocks) == (1 if suffix == "image" else 2)
    assert json.loads(blocks[0]["text"]) == failed
    if suffix == "projection":
        assert json.loads(blocks[1]["text"])["world_xyz"] == [1, 2, 3]
    elif suffix == "discarded":
        assert blocks[1]["text"] == parts[1]

    from rpent.planner.context.skim.text import truncated_observation

    for i in range(3):
        invalid = copy.deepcopy(request["input"][5]["output"])
        invalid[i]["text"] = "unknown"
        assert truncated_observation(invalid) is None


def test_mixed_read_preserves_experience_failure_and_coordinates(session):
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
    output = result["input"][5]["output"]
    assert output[:3] == blocks[:3]
    assert json.loads(output[3]["text"]) == {
        "camera": "wrist",
        "step": 0,
        "world_xyz": [1, 2, 3],
    }


def test_file_write_receipt_counts_as_protected_feedback():
    from rpent.planner.context.skim.text import text_candidates

    receipt = json.dumps({"path": "result.json", "bytes_written": 123})
    items = [
        {"type": "function_call", "call_id": "write", "name": "write_text_file"},
        {
            "type": "function_call_output",
            "call_id": "write",
            "output": [{"type": "input_text", "text": receipt}],
        },
    ]
    records, *_ = text_candidates(items, {1: 0}, {}, 2, "place cup")
    assert len(records) == 1
    assert records[0].text == receipt and records[0].protected


def test_exec_protects_coordinates_without_protecting_unrelated_text(session):
    projection = _projection()
    wrapper = {
        "status": "fulfilled",
        "value": {
            "content": [{"type": "text", "text": json.dumps(projection)}],
            "isError": False,
        },
    }
    batch = {
        "step": 0,
        "camera": "wrist",
        "results": [projection],
        "summary": {"median_xyz": [1, 2, 3]},
    }
    output = [
        {"type": "input_text", "text": json.dumps(value)} for value in (wrapper, batch)
    ]
    output.extend(
        {"type": "input_text", "text": f"ordinary result {i}."} for i in range(10)
    )
    request = _history()
    request["input"][4:4] = _exec_pair(
        "locate", "tools.mcp__rpent__back_project()", output
    )
    result = session.compact_request(request)
    blocks = next(
        i["output"]
        for i in result["input"]
        if i.get("call_id") == "locate" and "output" in i
    )
    assert len(blocks) < len(output)
    wrapped = json.loads(blocks[0]["text"])
    assert wrapped["status"] == "fulfilled"
    assert json.loads(wrapped["value"]["content"][0]["text"]) == {
        "camera": "wrist",
        "step": 0,
        "world_xyz": [1, 2, 3],
    }
    assert json.loads(blocks[1]["text"]) == batch


def test_native_mcp_evidence_with_reduced_actions_and_detached_images(
    session, tmp_path
):
    from PIL import Image

    strategy = SkimSelectionStrategy(
        session.config, session.adapter, evidence_dir=tmp_path
    )
    items = []
    result_id = 0
    for step in range(7):
        data = _snapshot(step, artifacts=["wrist.png"])
        image = io.BytesIO()
        Image.new("RGB", (9, 8), (step, 0, 0)).save(image, format="PNG")
        raw = image.getvalue()
        for payload in ({**data, "agent_elapsed_s": 3.5}, data):
            assert publish_result(
                tmp_path / f"result-{result_id}.json",
                ToolResult(data=payload, images=[raw]),
            )
            result_id += 1
        text = json.dumps([False, step, data["state"]["robot0_eef_pos"], True])
        items += _exec_pair(f"a{step}", "act()", [{"type": "input_text", "text": text}])
        items += _exec_pair(
            f"i{step}",
            "view()",
            [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,"
                    + base64.b64encode(raw).decode(),
                }
            ],
        )
    result = strategy.compact_request({"input": items})
    for name in ("images", "actions"):
        assert strategy.last_stats[name] == {"candidates": 5, "kept": 1}
    assert result["input"][-8:] == items[-8:]
    assert "robot0_eef_pos" not in json.dumps(result)

    # The same bytes at another step no longer identify a unique observation.
    duplicate = base64.b64decode(items[3]["output"][0]["image_url"].split(",")[1])
    assert publish_result(
        tmp_path / f"result-{result_id}.json",
        ToolResult(data=_snapshot(8, artifacts=["wrist.png"]), images=[duplicate]),
    )
    result = strategy.compact_request({"input": items})
    assert items[3] in result["input"]
    assert strategy.last_stats["images"]["candidates"] == 4


def test_mcp_coordinates_are_protected_by_value_not_array_shape(session, tmp_path):
    strategy = SkimSelectionStrategy(
        session.config, session.adapter, evidence_dir=tmp_path
    )
    assert publish_result(tmp_path / "result-0.json", ToolResult(data=_projection()))
    arrays = [json.dumps([3, 4, [1, 2, i]]) for i in range(12)]
    blocks = [{"type": "input_text", "text": v} for v in arrays]
    request = _history()
    request["input"][4:4] = _exec_pair("mixed", "load('b')", blocks)
    result = strategy.compact_request(request)
    kept = next(
        i["output"]
        for i in result["input"]
        if i.get("call_id") == "mixed" and "output" in i
    )
    assert blocks[3] in kept and len(kept) < len(blocks)


def test_mixed_lookup_scores_ordinary_results_with_protected_script_history(
    session, monkeypatch
):
    request = _history("custom_tool_call")
    code = "tools.mcp__rpent__read_text_file(); tools.mcp__rpent__back_project()"
    receipt = {"path": "MEMORY.md", "content": "index", "size": 5}
    values = [
        receipt,
        _projection(),
        {"error": "no depth"},
        *[{"match": i} for i in range(10)],
    ]
    blocks = [{"type": "input_text", "text": json.dumps(value)} for value in values]
    request["input"][4:4] = _exec_pair("mixed", code, blocks)
    comparisons = []
    monkeypatch.setattr(
        session.features, "similarity", lambda a, b: comparisons.append((a, b)) or 1.0
    )
    result = session.compact_request(request)
    call, output = [i for i in result["input"] if i.get("call_id") == "mixed"]
    assert call["input"] == code
    assert (blocks[3]["text"], code) in comparisons
    assert "index" in str(result["input"])
    assert json.loads(output["output"][1]["text"])["world_xyz"] == [1, 2, 3]
    assert blocks[2] in output["output"]
    assert len(output["output"]) < len(blocks)


def test_empty_codex_metadata_allows_history_selection(session):
    request = _history()
    messages = [i for i in request["input"] if i.get("role") == "assistant"]
    for message in messages:
        message["content"][0].update(annotations=[], logprobs=[])

    items = session.compact_request(request)["input"]
    assert session.last_stats["text"] == {"candidates": 6, "kept": 1}
    assert sum(message in items for message in messages[:-2]) == 1
    assert all(message in items for message in messages[-2:])


@pytest.mark.parametrize(
    "metadata",
    [
        {"annotations": [{"type": "url_citation"}]},
        {"logprobs": [{"token": "Stage", "logprob": -0.1}]},
    ],
)
def test_only_identified_plain_messages_are_editable(session, metadata):
    request = _history()
    anonymous, annotated = request["input"][4], request["input"][7]
    anonymous.pop("id")
    annotated["content"][0].update(metadata)
    result = session.compact_request(request)
    assert anonymous in result["input"]
    assert annotated in result["input"]
