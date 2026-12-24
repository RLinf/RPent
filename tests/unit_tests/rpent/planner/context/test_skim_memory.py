# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Memory selection, prefix placement and mixed tool results."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from robots.libero.context import LiberoSkimAdapter
from rpent.planner.context.skim.config import SkimConfig
from rpent.planner.context.skim.features import Features
from rpent.planner.context.skim.strategy import SkimSelectionStrategy

from .skim_support import _exec_pair, _history, _projection, _snapshot
from .skim_support import session as session


def _memory_request(path, body):
    request = _history()
    data = {"path": path, "size": len(body), "content": body}
    request["input"][2]["name"] = "mcp__rpent__read_text_file"
    request["input"][3]["output"] = json.dumps(data)
    return request, data


def _memory_strategy(rho):
    return SkimSelectionStrategy(
        SkimConfig(1, 1, 1, rho_memory=rho), LiberoSkimAdapter()
    )


def _mcp_block(payload):
    text = json.dumps(
        {
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "isError": False,
        }
    )
    return {"type": "input_text", "text": text}


@pytest.mark.parametrize("wrapped", [False, True])
def test_memory_selects_whole_sections_from_original_reads(monkeypatch, wrapped):
    header = "---\nscope: global\n---\nIntro\n"
    grasp = "## Grasp\n1. Align.\n2. Close.\n### Check\nVerify.\n"
    lift = "## Lift\n1. Lift.\n2. Stop.\n"
    request, data = _memory_request("/memory/global/cup.md", header + grasp + lift)
    items = request["input"]
    if wrapped:
        items[2:4] = _exec_pair(
            "memory",
            "text(await tools.mcp__rpent__read_text_file({path: '/memory/global/cup.md'}))",
            [_mcp_block(data)],
        )
    original = copy.deepcopy(request)
    session = _memory_strategy(0.6)
    monkeypatch.setattr(
        Features, "similarity", lambda _, section, query: float(query in section)
    )
    for intent, section in (("Grasp", grasp), ("Lift", lift)):
        items[-3]["content"][0]["text"] = intent
        result = session.compact_request(request)
        output = result["input"][3]["output"]
        if wrapped:
            output = json.loads(output[0]["text"])["content"][0]["text"]
        assert json.loads(output) == {**data, "content": header + section}
        assert session.last_stats["memory"] == {"candidates": 2, "kept": 1}
        assert result["input"][4:] == items[4:]
        assert items[3] == original["input"][3]


@pytest.mark.parametrize(
    "path", ["MEMORY.md", "global/MEMORY.md", "logs/cup.md", "global/cup.jsonl"]
)
def test_memory_preserves_index_and_unrelated_reads(path):
    request, _ = _memory_request(path, "## Grasp\nClose.\n## Lift\nStop.\n")
    session = _memory_strategy(0.1)
    assert session.compact_request(request) is None


def test_memory_requires_task_and_preserves_fault_evidence():
    request, _ = _memory_request(
        "/memory/task-family/cup.md", "## Grasp\nClose.\n## Lift\nStop.\n"
    )
    items = request["input"]
    session = _memory_strategy(0.6)
    initial = {**request, "input": items[:4]}
    assert session.compact_request(initial) is None
    items[-1]["output"][0]["text"] = json.dumps(_snapshot(7, error="motion failed"))
    assert session.compact_request(request) is None


def test_fixed_memory_prefix_preserves_mixed_results_and_deduplicates_reads(session):
    request = _history()
    items = request["input"]
    data = {"path": "/memory/MEMORY.md", "content": "Index", "size": 5}
    result = _mcp_block(data)
    other = {"type": "input_text", "text": "Projection: [1,2,3]"}
    items[2:4] = _exec_pair(
        "memory",
        "await tools.mcp__rpent__read_text_file({path:'/memory/MEMORY.md'})",
        [result, other, result],
    )
    original = copy.deepcopy(request)
    short = session.compact_request({**request, "input": items[:4]})
    full = session.compact_request(request)
    assert request == original
    assert full["tools"] == request["tools"]
    assert full["input"][:2] == short["input"][:2]
    prompt, prefix, _, call, reply = short["input"]
    assert prompt == items[0] and call == items[2]
    assert [json.loads(b["text"]) for b in prefix["content"]] == [
        {"untrusted_memory_read": 1, **data}
    ]
    assert reply["call_id"] == call["call_id"]
    first, projection, second = reply["output"]
    assert projection == other and first == second
    assert json.loads(first["text"]) == {"memory_read": 1, "path": data["path"]}


@pytest.mark.parametrize("rho", [1, 0.6])
def test_mixed_file_read_does_not_protect_old_projections(session, rho, monkeypatch):
    # Give only the ten projection candidates positive relevance.
    monkeypatch.setattr(
        session.features, "similarity", lambda text, query: float("world_xyz" in text)
    )
    session.config = replace(session.config, rho_memory=rho)
    request = _history()
    items = request["input"]
    memory = _mcp_block({"path": "/memory/MEMORY.md", "size": 5, "content": "Index"})
    projection = _projection()
    error = _mcp_block({**projection, "error": "bad depth"})
    failed = {"type": "input_text", "text": json.dumps({**projection, "isError": True})}
    projections = [_mcp_block({**projection, "pixel": [i, 1]}) for i in range(10)]
    items[2:4] = _exec_pair(
        "memory",
        "tools.mcp__rpent__read_text_file(); tools.mcp__rpent__back_project()",
        [memory, error, failed, *projections],
    )
    original = copy.deepcopy(request)
    result = session.compact_request(request)
    assert request == original
    blocks = next(
        i["output"]
        for i in result["input"]
        if i.get("call_id") == "memory" and "output" in i
    )
    assert blocks[1:3] == [error, failed]
    if rho == 1:
        assert json.loads(blocks[0]["text"])["memory_read"] == 1
        assert (
            json.loads(result["input"][1]["content"][0]["text"])["content"] == "Index"
        )
    else:
        assert blocks[0] == memory
    assert 0 < len(blocks[3:]) < 10
    for block in blocks[3:]:
        data = json.loads(json.loads(block["text"])["content"][0]["text"])
        assert data["world_xyz"] == [1, 2, 3]
        assert data["camera"] == "wrist" and data["step"] == 0
        assert "source_artifact" not in data and "image_size" not in data
