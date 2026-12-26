# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the registered adapter via the production PR strategy."""

import base64
import copy
import io
from dataclasses import replace

import pytest
from PIL import Image

from tests.unit_tests.rpent.planner.context.skim_support import (
    append_snapshot,
    put_snapshot,
    robot_strategy,
    snapshot_at,
)


def history(images=False):
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "red").save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    items = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Transfer cup to left hand"}],
        }
    ]
    for step in range(8):
        state = {
            "coordinate_frame": "right_base",
            "joint_health": {"left": {"status": "ok"}, "right": {"status": "ok"}},
        }
        for arm in ("left", "right"):
            state[f"{arm}_arm"] = {
                "tcp_pose": [0.4, 0.7 if arm == "left" else 0, 0.3, 0, 0, 0, 1],
                "tcp_pose_frame": "right_base",
                "raw_tcp_pose": [0.4, 0, 0.3, 0, 0, 0, 1],
                "gripper_open": step < 2 if arm == "right" else True,
            }
        snapshot = {
            "step": step,
            "state": state,
            "task_language": "Transfer cup to left hand",
            "image_block_order": ["d455"],
            "log": {
                "command": {
                    "action": "move_delta",
                    "arm": "left",
                    "delta_xyz": [0, 0.01, 0],
                },
                "result": {"ok": True, "details": "diagnostic " * 200},
            },
        }
        call = {
            "type": "custom_tool_call",
            "call_id": str(step),
            "input": "original call",
        }
        append_snapshot(items, call, snapshot, images, url)
    return {"input": items}


@pytest.mark.parametrize("flat", [True, False])
def test_handoff_and_hardware_faults(flat):
    req = history(images=True)
    motion = snapshot_at(req, 4)
    motion["log"]["command"]["delta_xyz"] = [0.05, 0.01, 0]
    put_snapshot(req, 4, motion)
    critical = snapshot_at(req, 3)
    critical["state"]["joint_health"]["left"]["status"] = "critical"
    put_snapshot(req, 3, critical)
    cameras = {
        "image_left_wrist_path": "left.png",
        "available_camera_views": ["left_wrist", "d455"],
    }
    put_snapshot(req, 7, {**snapshot_at(req, 7), **cameras})
    if flat:
        for step in range(8):
            row = snapshot_at(req, step)
            row["step_idx"] = row.pop("step")
            row.update(row.pop("log"))
            put_snapshot(req, step, row)
    original = copy.deepcopy(req)
    strategy = robot_strategy("dual_franka")
    out = strategy.compact_request(req)
    assert req == original
    for step in (1, 2, 3):
        assert out["input"][2 + 2 * step] == req["input"][2 + 2 * step]
    assert cameras.items() <= snapshot_at(out, 7).items()
    assert len(snapshot_at(out, 7)["state"]) >= 3
    assert snapshot_at(out, 7)["image_cameras"] == ["d455"]
    assert any(snapshot_at(out, i).get("context_omitted") for i in (0, 1, 4, 5))
    assert strategy.last_stats["images"]["candidates"] > 0


def test_pose_and_frame_precision():
    adapter = robot_strategy("dual_franka").adapter
    value = snapshot_at(history(), 0)
    left = value["state"]["left_arm"]
    left["tcp_pose"] = "[0 0 0 0 0 0 1]"
    state = adapter.score_state(value["state"])
    assert state["left_eef_quat"] == [0.0, 0.0, 0.0, 1.0]
    assert state["left_tcp_position"] == [0.4, 0, 0.3]
    left["tcp_pose"] = "[1 2 ...]"
    assert "left_eef_quat" not in adapter.score_state(value["state"])
    outcome = value["log"]["result"]
    outcome.update(
        raw_tcp_pose_frame="left_base",
        coordinate_frame="right_base",
        start_raw_tcp_pose=[1],
        start_tcp_pose=[1],
    )
    obs = adapter.observation(value)
    assert "start_raw_tcp_pose" in adapter.compact(obs, {}, obs)["log"]["result"]
    outcome["coordinate_frame"] = "left_base"
    assert "start_raw_tcp_pose" not in adapter.compact(obs, {}, obs)["log"]["result"]


def test_unknown_camera_order_and_truncated_tool_remain_opaque():
    req = history(images=True)
    value = snapshot_at(req, 0)
    value.pop("image_block_order")
    put_snapshot(req, 0, value)
    req["input"][4]["output"][0]["text"] = '{"step_idx": 1, "state": ...'
    out = robot_strategy("dual_franka").compact_request(req)
    assert out["input"][:5] == req["input"][:5]


def test_stationary_actions_keep_all_zero_mass_candidates():
    req = history()
    for step in range(8):
        state = snapshot_at(req, step)
        state["state"]["right_arm"]["gripper_open"] = True
        put_snapshot(req, step, state)
    strategy = robot_strategy("dual_franka")
    result = strategy.compact_request(req)
    assert strategy.last_stats["actions"] == {"kept": 6, "candidates": 6}
    assert all("state" in snapshot_at(result, i) for i in range(8))


def test_omitted_actions_keep_image_pose_and_selected_states_drop_raw_buffers():
    source = history(images=True)
    row = snapshot_at(source, 4)
    row["log"]["command"]["delta_xyz"] = [0.05, 0, 0]
    put_snapshot(source, 4, row)
    for i in range(8):
        row = snapshot_at(source, i)
        row["state"]["left_arm"].update(gripper_position=0.04, joint_torques=[1] * 7)
        put_snapshot(source, i, row)
    original = copy.deepcopy(source)
    strategy = robot_strategy("dual_franka")
    strategy.config = replace(strategy.config, rho_image=1)
    result = strategy.compact_request(source)
    assert original == source
    assert snapshot_at(result, 0)["context_omitted"]
    assert snapshot_at(result, 0)["result"]["ok"]
    for i in (0, 7):
        state = snapshot_at(result, i)["state"]
        arm = state["left_arm"]
        assert arm["tcp_pose_frame"] == "right_base" and arm["gripper_position"] == 0.04
        assert "raw_tcp_pose" not in arm and "joint_torques" not in arm
        assert state["right_arm"]["gripper_open"] == (i < 2)
    row["state"]["left_arm"].pop("tcp_pose")
    assert "raw_tcp_pose" in strategy.adapter.compact_state(row["state"])["left_arm"]
