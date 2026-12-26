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

from .skim_support import _exec_pair, _history, _memory_request, _projection, _snapshot
from .skim_support import session as session


def _memory_strategy(rho):
    return SkimSelectionStrategy(
        SkimConfig(1, 1, 1, rho_memory=rho), LiberoSkimAdapter()
    )


def _mcp_block(payload, *, settled=False):
    result = {
        "content": [{"type": "text", "text": json.dumps(payload)}],
        "isError": False,
    }
    if settled:
        result = {"status": "fulfilled", "value": result}
    return {"type": "input_text", "text": json.dumps(result)}


@pytest.mark.parametrize("wrapped", [None, "mcp", "settled"])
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
            [_mcp_block(data, settled=wrapped == "settled")],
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
            envelope = json.loads(output[0]["text"])
            if wrapped == "settled":
                assert envelope["status"] == "fulfilled"
                envelope = envelope["value"]
            output = envelope["content"][0]["text"]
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
        [result, other, _mcp_block(data, settled=True)],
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
def test_mixed_file_read_preserves_all_projection_coordinates(session, rho):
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
    assert len(blocks[3:]) == len(projections)
    for i, block in enumerate(blocks[3:]):
        data = json.loads(json.loads(block["text"])["content"][0]["text"])
        assert data["pixel"] == [i, 1]
        assert data["world_xyz"] == [1, 2, 3]
        assert data["camera"] == "wrist" and data["step"] == 0
        assert "source_artifact" not in data and "image_size" not in data


def test_robot_reference_uses_enabled_schemas_only(monkeypatch):
    from robots.libero import tools
    from rpent.planner.context.skim.cache_prefix import tool_reference
    from rpent.tools import iter_tools

    monkeypatch.setattr("rpent.utils.templates.default_variables", lambda: {})
    enabled = [t for t in iter_tools(tools.LiberoPrimitives) if t.name == "move_pose"]
    ref = tool_reference(enabled, LiberoSkimAdapter.reference_tools())
    assert list(ref) == ["mcp__rpent__move_pose"]
    schema = ref["mcp__rpent__move_pose"]["inputSchema"]
    assert "xyz" not in schema.get("required", ())
    assert "quaternion_xyzw" in schema["properties"]


@pytest.mark.parametrize("tag", ["multi_agent_role", "multi_agent_mode"])
def test_trim_only_standalone_runtime_blocks(tag):
    from rpent.planner.context.skim.cache_prefix import apply_prefix

    def block(text):
        return {"type": "input_text", "text": text}

    runtime = f"<{tag}>\nagent\n</{tag}>"
    keep = [
        block(f"{runtime}\nKeep this instruction."),
        block(f"{runtime}\nKeep this instruction.\n{runtime}"),
        block(f"<{tag}>unfinished"),
        block(f"<{tag}>mismatched</other>"),
    ]
    developer = {"role": "developer", "content": [block(f"  {runtime}\n"), *keep]}
    user = {"role": "user", "content": [block(runtime)]}
    result = apply_prefix({"input": [developer, user]}, {}, None)
    assert result["input"] == [{**developer, "content": keep}, user]


def test_robot_prefix_and_lookup_preserve_unknown_tools_and_evidence(session):
    name = "mcp__rpent__test"
    session.tool_reference = {
        name: {
            "description": "Test",
            "inputSchema": {"properties": {"x": {"type": "number"}}},
        }
    }

    def block(text):
        return {"type": "input_text", "text": text}

    definition = {
        "name": name,
        "description": "Test\n\nexec tool declaration:\n```ts\ndeclare const tools: { "
        + name
        + "(args: {\n  x?: number;\n}): Promise<CallToolResult>; };\n```",
    }
    changed = {
        **definition,
        "description": definition["description"].replace("x?:", "x:"),
    }
    retyped = {
        **definition,
        "description": definition["description"].replace("number", "string"),
    }
    others = [changed, retyped, {"name": "unrelated", "description": "Other"}]
    runtime = [
        {"type": "namespace", "name": "clock"},
        {
            "type": "namespace",
            "name": "functions",
            "tools": [{"name": "exec"}, {"name": "request_user_input"}],
        },
    ]
    task = {
        "type": "message",
        "role": "user",
        "content": [block("<multi_agent_mode>user data")],
    }
    source = {
        "tools": runtime,
        "input": [
            {"type": "additional_tools", "tools": runtime},
            {
                "type": "message",
                "role": "developer",
                "content": [
                    block("<multi_agent_role>agent</multi_agent_role>"),
                    block("keep"),
                ],
            },
            task,
        ],
    }
    original = copy.deepcopy(source)
    first = session.compact_request(source)
    assert original == source
    assert (
        first["tools"]
        == first["input"][0]["tools"]
        == [{**runtime[1], "tools": [{"name": "exec"}]}]
    )
    assert first["input"][1]["content"] == [block("keep")]
    assert first["input"][3] == task
    projection = block(json.dumps(_projection()))
    source["input"] += _exec_pair(
        "lookup",
        "text(ALL_TOOLS)",
        [
            block(json.dumps([definition, *others])),
            projection,
            block(json.dumps(definition)),
        ],
    )
    result = session.compact_request(source)
    assert result["input"][:4] == first["input"]
    output = result["input"][-1]["output"]
    assert json.loads(output[0]["text"]) == [{"name": name}, *others]
    assert output[1] == projection
    assert json.loads(output[2]["text"]) == {"name": name}
    assert session.compact_request(result) is None
