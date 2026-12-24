# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the registered adapter via the production PR strategy."""

import copy
import json

import pytest

from tests.unit_tests.rpent.planner.context.skim_support import robot_strategy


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
    "failure", [{"error": "timeout"}, {"success": False}, {"status": "cancelled"}]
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
