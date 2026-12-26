# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the registered adapter via the production PR strategy."""

import base64
import copy
import io
import json
from dataclasses import replace

import pytest
from PIL import Image

from robots.yam.context import YamAdapter
from rpent.planner.context.skim.selection import orientation_difference
from tests.unit_tests.rpent.planner.context.skim_support import (
    append_snapshot,
    put_snapshot,
    robot_strategy,
    snapshot_at,
)


def history(*, images=0, custom=False):
    output = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(output, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()
    items = [
        {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Stop if the operator intervenes; tidy the table.",
                }
            ],
        }
    ]
    for step in range(8):
        status = {
            "episode_id": "episode-a",
            "eval_success": False,
            "ready_for_motion": True,
            "operator_success_receipt": None,
        }
        snapshot = {
            "step": step,
            "terminated": False,
            "task_language": "tidy the table",
            "image_block_order": ["top", "left", "right"][:images],
            "truncated": False,
            "state": {
                "step_idx": step,
                "robot_state": {
                    "qpos": [0] * 6 + [0.5 + 0.05 * step] + [0] * 6 + [1.0],
                    "left_eef_pose": [0.3, 0.1, 0.4, 1, 0, 0, 0],
                    "right_eef_pose": [0.4, -0.3, 0.4, 1, 0, 0, 0],
                    "world_frame": "left_base",
                },
                "episode_status": status,
            },
            "log": {
                "command": {
                    "action": "move_to",
                    "arm": "right",
                    "xyz": [0.4, -0.3, 0.4],
                    "quat": [1, 0, 0, 0],
                    "xyz_bounds": [[0, -1, 0], [1, 0, 1]],
                },
                "result": {
                    "completed": True,
                    "success": True,
                    "stop_reason": "settled",
                    "executed_steps": 5,
                    "requested_steps": 5,
                    "waypoints": [[0] * 14] * 50,
                    "servo": {"trace": ["diagnostics"] * 100, "stop_reason": "settled"},
                },
            },
        }
        kind = "custom_tool_call" if custom else "function_call"
        call = {
            "type": kind,
            "call_id": str(step),
            "name": "exec" if custom else "move_to",
        }
        call.update(
            {"input": "tools.mcp__rpent__move_to({arm: 'right'})"}
            if custom
            else {"arguments": json.dumps(snapshot["log"]["command"])}
        )
        append_snapshot(items, call, snapshot, images, url)
    return {"input": items}


@pytest.mark.parametrize("custom", [True, False])
def test_yam_receipts_and_image_selection(custom):
    req = history(images=3, custom=custom)
    original = copy.deepcopy(req)
    strategy = robot_strategy("yam")
    result = strategy.compact_request(req)
    assert req == original
    assert (
        strategy.last_stats["images"]["kept"]
        < strategy.last_stats["images"]["candidates"]
    )
    assert any(snapshot_at(result, i).get("context_omitted") for i in range(1, 6))
    assert snapshot_at(result, 7)["state"] == snapshot_at(req, 7)["state"]
    assert "trace" not in snapshot_at(result, 7)["log"]["result"]["servo"]
    assert snapshot_at(result, 7)["image_cameras"] == ["top", "left", "right"]
    assert [i.get("call_id") for i in result["input"]] == [
        i.get("call_id") for i in req["input"]
    ]


@pytest.mark.parametrize(
    "patch",
    [
        {"completed": False},
        {"stop_reason": "collision_guard"},
        {"stop_reason": "no_progress"},
        {"operator_input_required": True},
        {"error": "timeout"},
        {"success": False},
    ],
)
def test_failed_and_operator_motion_results_are_protected(patch):
    request = history()
    value = snapshot_at(request, 2)
    value["log"]["result"].update(patch)
    put_snapshot(request, 2, value)

    result = robot_strategy("yam").compact_request(request)
    assert snapshot_at(result, 2) == value


@pytest.mark.parametrize(
    "patch",
    [
        {"operator_ready_receipt": {"id": "r"}},
        {"episode_id": "new"},
        {"stop_requested": True},
    ],
)
def test_preserve_episode_boundaries(patch):
    req = history(images=3)
    value = snapshot_at(req, 3)
    value["state"]["episode_status"].update(patch)
    put_snapshot(req, 3, value)
    out = robot_strategy("yam").compact_request(req)
    assert snapshot_at(out, 3) == value
    assert out["input"][8] == req["input"][8]


@pytest.mark.parametrize("legacy", [False, True])
def test_pose_scoring_accepts_numeric_and_legacy_numpy_arrays_without_rewriting(legacy):
    state = snapshot_at(history(), 0)["state"]
    if legacy:
        for key in ("qpos", "left_eef_pose", "right_eef_pose"):
            state["robot_state"][key] = (
                "[" + " ".join(map(str, state["robot_state"][key])) + "]"
            )
    original = copy.deepcopy(state)
    score = YamAdapter.score_state(state)
    assert score["right_tcp_position"] == [0.4, -0.3, 0.4]
    assert score["left_gripper_position"] == 0.5
    assert score["right_gripper_position"] == 1
    rotated = dict(score, left_eef_quat=[-1, 0, 0, 0])
    assert (
        orientation_difference(
            score, rotated, fields=("left_eef_quat", "right_eef_quat")
        )
        == 0
    )
    rotated["left_eef_quat"] = [0, 1, 0, 0]
    assert (
        orientation_difference(
            score, rotated, fields=("left_eef_quat", "right_eef_quat")
        )
        == 0.5
    )
    assert state == original
    state["robot_state"]["world_frame"] = "right_base"
    assert "right_tcp_position" not in YamAdapter.score_state(state)


@pytest.mark.parametrize("pose", ["[1 2 ...]", [0] * 6, [float("nan")] * 7])
def test_invalid_pose_is_not_scored(pose):
    state = {"robot_state": {"world_frame": "left_base", "left_eef_pose": pose}}
    assert YamAdapter.score_state(state) == {}


def test_yam_tool_reports_actual_image_order_when_middle_file_missing(
    toolkit_factory, monkeypatch
):
    toolkit = toolkit_factory()
    toolkit.execute_tool("render", {})
    state = toolkit._state
    original_load = state.load_bytes

    def load(name, **kwargs):
        if name == "left_rgb.png":
            raise FileNotFoundError(name)
        return original_load(name, **kwargs)

    monkeypatch.setattr(state, "load_bytes", load)
    result = toolkit.execute_tool("view_env_state", {})
    obs = robot_strategy("yam").adapter.observation(result.data)
    assert obs.cameras == ("top", "right")
    assert len(result.images) == 2


def test_yam_omitted_image_keeps_robot_and_operator_evidence():
    source = history(images=3)
    for i in range(8):
        row = snapshot_at(source, i)
        row["state"].update(
            diagnostics={"trace": [1] * 50}, artifacts=["top_rgb.png"], custom=12
        )
        put_snapshot(source, i, row)
    original = copy.deepcopy(source)
    strategy = robot_strategy("yam")
    strategy.config = replace(strategy.config, rho_image=1)
    result = strategy.compact_request(source)
    assert original == source
    assert snapshot_at(result, 1)["context_omitted"]
    for i in (1, 7):
        state = snapshot_at(result, i)["state"]
        assert "diagnostics" not in state and "artifacts" not in state
        assert state["custom"] == 12
        assert (
            state["episode_status"] == snapshot_at(source, i)["state"]["episode_status"]
        )
        assert state["robot_state"] == snapshot_at(source, i)["state"]["robot_state"]
    assert "waypoints" not in snapshot_at(result, 7)["log"]["result"]
