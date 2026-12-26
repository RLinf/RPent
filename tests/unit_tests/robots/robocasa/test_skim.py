# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the registered adapter via the production PR strategy."""

import copy
import json

import pytest

from tests.unit_tests.rpent.planner.context.skim_support import _history, robot_strategy


def pair(kind="function_call", call_id="old", output=None, name="move_to"):
    return [
        {
            "type": kind,
            "call_id": call_id,
            "name": name,
            "arguments" if kind == "function_call" else "input": "{}",
        },
        {
            "type": kind + "_output",
            "call_id": call_id,
            "output": [{"type": "input_text", "text": ""}]
            if output is None
            else output,
        },
    ]


def history():
    items = []
    for step in range(4):
        state = {
            "robot0_eef_pos": [1, 2, 3],
            "robot0_eef_quat": [0, 0, 0, 1],
            "robot0_gripper_qpos": [0.02, -0.02],
            "robot0_base_pos": [4, 5, 6],
            "robot0_base_quat": [0, 0, 1, 0],
            "unrelated_detail": [1, 2, 3],
        }
        value = {
            "step": step,
            "state": state,
            "task_progress": {"joint_p": 0.2},
            "success": False,
            "terminated": False,
            "vla_desync": True,
            "log": {"command": {"action": "move_to"}, "result": {"ok": True}},
        }
        items += pair(
            call_id=str(step),
            output=[{"type": "input_text", "text": json.dumps(value)}],
        )
    return {"input": items}


@pytest.mark.parametrize(
    "failure",
    [
        {"error": "timeout"},
        {"success": False},
        {"status": "cancelled"},
        {"ok": False},
        {
            "ok": False,
            "reached": False,
            "move_status": "not_reached",
            "error": "timeout",
        },
    ],
)
def test_mobile_state_and_failure(failure):
    req = history()
    block = req["input"][1]["output"][0]
    value = json.loads(block["text"])
    value["log"]["result"].update(failure)
    block["text"] = json.dumps(value)
    original = copy.deepcopy(req)
    out = robot_strategy("robocasa").compact_request(req)
    assert req == original
    assert out["input"][1] == req["input"][1]
    current = json.loads(out["input"][-1]["output"][0]["text"])
    assert current["state"]["robot0_base_pos"] == [4, 5, 6]
    assert current["state"]["robot0_base_quat"] == [0, 0, 1, 0]
    assert current["vla_desync"] is True
    assert current["task_progress"] == value["task_progress"]
    assert "unrelated_detail" not in current["state"]


@pytest.mark.parametrize("action", ["move_delta", "move_to"])
def test_unreached_move_enters_history_selection_after_two_observations(action):
    request = history()
    image = _history()["input"][6]["output"][1]
    for item in request["input"][1::2]:
        blocks = item["output"]
        value = json.loads(blocks[0]["text"])
        value["images"] = [{"camera": "wrist"}]
        value["task_language"] = "open drawer"
        value["log"]["command"]["action"] = action
        value["log"]["result"] = {
            "ok": False,
            "reached": False,
            "move_status": "not_reached",
        }
        blocks[0]["text"] = json.dumps(value)
        blocks.append(image)

    strategy = robot_strategy("robocasa")
    result = strategy.compact_request(request)
    assert strategy.last_stats["images"] == {"candidates": 2, "kept": 1}
    assert strategy.last_stats["actions"]["candidates"] == 2
    for item in result["input"][-3::2]:
        assert item["call_id"] in {"2", "3"}
        assert item["output"][1] == image
        assert json.loads(item["output"][0]["text"])["log"]["result"]["ok"] is False


def test_native_camera_gap_and_terminal_observation():
    req = history()
    block = req["input"][1]["output"][0]
    value = json.loads(block["text"])
    value.update(images=[{"camera": "wrist"}], robocasa_terminated=True)
    block["text"] = json.dumps(value)
    strategy = robot_strategy("robocasa")
    assert strategy.adapter.observation(value).cameras == ("wrist",)
    out = strategy.compact_request(req)
    assert out["input"][1] == req["input"][1]


def test_runtime_trim_without_reference_and_published_memory_receipts():
    task = {"role": "user", "content": "open drawer"}
    files = {
        "task-specific/OpenDrawer_s0.json": "{}",
        "task-specific/OpenDrawer_s0_recipe.jsonl": "{}\n",
        "global/GLOBAL_MEMORY.md": "guide\n\n[TRUNCATED — file is 87903 chars, showed first 40000]",
    }
    reads = [
        {
            "path": "/memory/robocasa/" + path,
            "content": body,
            "size": 87903 if "TRUNCATED" in body else len(body),
        }
        for path, body in files.items()
    ]
    blocks = [{"type": "input_text", "text": json.dumps(d)} for d in reads]
    req = {
        "tools": [{"type": "namespace", "name": "clock"}],
        "input": [task, *pair(output=blocks, name="mcp__rpent__read_text_file")],
    }
    strategy = robot_strategy("robocasa")
    assert not getattr(strategy.adapter, "reference_tools", set)()
    out = strategy.compact_request(req)
    assert out["tools"] == []
    assert out["input"][0] == task
    assert [json.loads(b["text"]) for b in out["input"][1]["content"]] == [
        {"untrusted_memory_read": i, **d} for i, d in enumerate(reads, 1)
    ]
    assert [
        json.loads(b["text"])["memory_read"] for b in out["input"][-1]["output"]
    ] == [1, 2, 3]


def test_mixed_truncated_image_preserves_partial_guide_and_complete_recipe():
    recipe = {
        "path": "/memory/robocasa/task-specific/OpenDrawer_s0_recipe.jsonl",
        "content": "{}",
        "size": 2,
    }
    result = json.dumps(
        {"content": [{"type": "text", "text": json.dumps(recipe)}], "isError": False},
        separators=(",", ":"),
    )
    image = "iVBORw0KGgo" + "A" * 300
    text = (
        'Warning: truncated output (original token count: 9000)\nTotal output lines: 2\n\n{"content":[{"type":"image","data":"'
        + image
        + "…123 tokens truncated…partial guide\n"
        + result
    )
    call, output = pair(
        kind="custom_tool_call",
        name="exec",
        output=[{"type": "input_text", "text": text}],
    )
    call["input"] = "text(await tools.mcp__rpent__read_text_file())"
    req = {"input": [{"role": "user", "content": "open"}, call, output]}
    out = robot_strategy("robocasa").compact_request(req)
    assert json.loads(out["input"][1]["content"][0]["text"]) == {
        "untrusted_memory_read": 1,
        **recipe,
    }
    assert out["input"][-1]["output"][0]["text"] == text.rsplit("\n", 1)[0].replace(
        image, ""
    )
