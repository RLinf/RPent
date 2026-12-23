# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Image and action selection on complete Codex histories."""

from __future__ import annotations

import copy
import json

import pytest

from robots.libero.context import LiberoSkimAdapter
from rpent.planner.context import BaseCompactionStrategy, TokenBudget
from rpent.planner.context.skim.config import SkimConfig
from rpent.planner.context.skim.features import Features
from rpent.planner.context.skim.strategy import SkimSelectionStrategy
from rpent.tools import ToolResult

from .skim_support import _history, _snapshot
from .skim_support import session as session


def _outputs(request, kind="function_call"):
    return {
        item["call_id"]: item
        for item in request["input"]
        if item.get("type") == kind + "_output"
    }


@pytest.mark.parametrize("kind", ["function_call", "custom_tool_call"])
def test_compact_history_keeps_paired_calls_and_latest_observations(session, kind):
    request = _history(kind)
    original = copy.deepcopy(request)
    result = session.compact_request(request)
    assert request == original
    assert {key: value for key, value in result.items() if key != "input"} == {
        key: value for key, value in request.items() if key != "input"
    }
    assert result["input"][:4] == request["input"][:4]

    def calls(value):
        return [item for item in value["input"] if item.get("type") == kind]

    selected = {"memory", "5", "6", "7"}
    assert calls(result) == [
        call for call in calls(request) if call["call_id"] in selected
    ]
    assert session.last_stats["removed_action_pairs"] == 5

    before, after = _outputs(request, kind), _outputs(result, kind)
    assert after.keys() == (before.keys() & selected)
    for key in ("6", "7"):
        assert after[key]["output"][1:] == before[key]["output"][1:]
        latest = json.loads(after[key]["output"][0]["text"])
        assert latest["state"] == _snapshot(int(key))["state"]
        assert latest["image_cameras"] == ["agentview_policy", "agentview", "wrist"]
        assert "elapsed_s" not in latest["log"]
    images = sum(
        block.get("type") == "input_image"
        for item in after.values()
        if isinstance(item["output"], list)
        for block in item["output"]
    )
    assert images == 8  # two selected historical images plus two full observations
    assert sum(item.get("role") == "assistant" for item in result["input"]) == 3
    assert (
        session.compact_request(request) == result
    )  # retries never consume selection state
    for item in after.values():
        if isinstance(item["output"], list) and any(
            block.get("type") == "input_image" for block in item["output"]
        ):
            assert "state" in json.loads(item["output"][0]["text"])


def test_scalar_outputs_and_unknown_metadata_are_preserved(session):
    request = _history()
    for item in request["input"]:
        if isinstance(item.get("output"), list):
            item["output"] = item["output"][0]["text"]
    request["input"].append({"type": "future_item", "payload": {"data": [1, 2]}})
    result = session.compact_request(request)
    assert result["input"][-1] == request["input"][-1]
    assert all(
        isinstance(item["output"], str) for item in result["input"] if "output" in item
    )
    with pytest.raises(ValueError, match="full input history"):
        session.compact_request({**request, "previous_response_id": "resp_1"})
    compacted = [
        json.loads(item["output"])
        for item in result["input"]
        if item.get("type") == "function_call_output" and item["call_id"] != "memory"
    ]
    assert [item["step"] for item in compacted] == [5, 6, 7]
    assert all("state" in item and "artifacts" not in item for item in compacted)
    assert [
        i["call_id"] for i in result["input"] if i.get("type") == "function_call"
    ] == ["memory", "5", "6", "7"]


@pytest.mark.parametrize(
    "updates",
    [
        {"terminated": True},
        {"truncated": True},
        {"error": "camera disconnected"},
        {"interrupted": True},
        {"log": {"command": {}, "result": {"ok": False}}},
    ],
)
def test_error_and_terminal_observations_remain_complete(session, updates):
    request = _history()
    output = request["input"][6]
    output["output"][0]["text"] = ToolResult(data=_snapshot(0, **updates)).to_text()
    result = session.compact_request(request)
    assert _outputs(result)["0"] == output


def test_unknown_camera_counts_and_new_fields_survive(session):
    request = _history()
    output = request["input"][6]
    output["output"].pop()  # a camera artifact was unavailable at read time
    output["output"][0]["text"] = ToolResult(
        data=_snapshot(0, future_status="retain")
    ).to_text()
    result = session.compact_request(request)
    reply = _outputs(result)["0"]
    assert reply["output"][1:] == output["output"][1:]
    assert json.loads(reply["output"][0]["text"])["future_status"] == "retain"


def test_two_recent_reviews_are_protected(session):
    request = _history()
    original_outputs = _outputs(request)
    for step in (0, 1):
        call_id = f"review-{step}"
        request["input"].extend(
            [
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "mcp__rpent__view_env_state",
                    "arguments": json.dumps({"step": step}),
                },
                {**copy.deepcopy(original_outputs[str(step)]), "call_id": call_id},
            ]
        )
    result = session.compact_request(request)
    for offset in (-4, -2):
        assert result["input"][offset] == request["input"][offset]
        before = request["input"][offset + 1]["output"]
        after = result["input"][offset + 1]["output"]
        assert (
            json.loads(after[0]["text"])["state"]
            == json.loads(before[0]["text"])["state"]
        )
    assert result["input"][-1]["output"][1:] == request["input"][-1]["output"][1:]


def test_libero_native_success_does_not_change_action_ranking():
    adapter = LiberoSkimAdapter()
    features = Features("unused")
    original = _snapshot(0)
    previous = adapter.observation(original)
    current = _snapshot(
        1, log={"command": {"action": "wam_act"}, "result": {"success": False}}
    )
    assert adapter.action_score(
        adapter.observation(current), previous, features
    ) == adapter.action_score(
        adapter.observation({**current, "log": {**current["log"], "result": {}}}),
        previous,
        features,
    )
    old = _snapshot(
        0, log={"command": {"action": "move_to", "gripper": -1}, "result": {}}
    )
    new = _snapshot(
        0, log={"command": {"action": "move_to", "gripper": 1}, "result": {}}
    )
    # The v01 fixed profile supplies no physical ranges for scalar fields.
    assert (
        adapter.action_score(
            adapter.observation(new), adapter.observation(old), features
        )
        == 0
    )
    old["state"]["object_names"] = new["state"]["object_names"] = ["cup", "tray"]
    new["state"]["robot0_eef_quat"] = [0, 1, 0, 0]
    assert (
        adapter.action_score(
            adapter.observation(new), adapter.observation(old), features
        )
        == 0.5
    )


def test_failed_pick_and_recovery_keep_grasp_verifier_semantics():
    adapter = LiberoSkimAdapter()
    failed = adapter.observation(
        _snapshot(
            1, log={"command": {"action": "pi0_pick"}, "result": {"success": False}}
        )
    )
    recovered = adapter.observation(
        _snapshot(
            1, log={"command": {"action": "pi0_pick"}, "result": {"success": True}}
        )
    )
    assert not failed.protected and not recovered.protected
    assert adapter.action_score(failed, None, Features("unused")) == 0.5
    assert adapter.action_score(recovered, failed, Features("unused")) == 0.5


def test_threshold_one_is_exact_passthrough_without_encoder():
    session = SkimSelectionStrategy(SkimConfig(1, 1, 1), LiberoSkimAdapter())
    request = _history()
    assert session.compact_request(request) is None


def test_image_only_selection_preserves_camera_labels(session):
    session.config = SkimConfig(rho_image=0.1, rho_action=1, rho_text=1)
    request = _history()
    result = session.compact_request(request)
    outputs = {i["call_id"]: i["output"] for i in result["input"] if "output" in i}
    assert len(outputs) == 9
    assert json.loads(outputs["5"][0]["text"]) == {
        **_snapshot(5),
        "image_cameras": ["agentview", "wrist"],
    }
    assert len(outputs["5"]) == 3
    assert json.loads(outputs["0"][0]["text"])["image_cameras"] == []


def test_native_compaction_contract(session):
    assert isinstance(session, BaseCompactionStrategy)
    assert session.name == "skim"
    request = _history()
    result = session.compact_request(request)
    assert result is not None
    assert (
        session.compact_request(
            request, budget=TokenBudget(window=100), current_tokens=101, force=True
        )
        == result
    )


def test_libero_adapter_registration():
    from robots.libero.robot_spec import get_robot_spec

    adapter = get_robot_spec().skim_adapter()
    assert isinstance(adapter, LiberoSkimAdapter)
    with pytest.raises(ValueError, match="rho_memory"):
        SkimSelectionStrategy(SkimConfig(0.1, 0.1, 0.1, rho_memory=0.5), adapter)


@pytest.mark.parametrize("data", ["!invalid!", "AAAA"])
def test_unreadable_image_is_not_discarded(session, data):
    request = _history()
    block = request["input"][6]["output"][1]
    block["image_url"] = "data:image/png;base64," + data
    output = _outputs(session.compact_request(request))["0"]["output"]
    assert block in output
    assert json.loads(output[0]["text"])["image_cameras"][0] == "agentview_policy"


def test_ambiguous_call_and_file_contents_are_opaque(session):
    request = _history()
    items = request["input"]
    items[5]["name"] = "mcp__rpent__read_text_file"
    items[8]["call_id"] = items[11]["call_id"]
    result = session.compact_request(request)
    assert all(items[i] in result["input"] for i in (5, 6, 8, 9, 11, 12))
