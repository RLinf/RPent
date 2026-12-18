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

"""Validate the ARX5 planner prompt without a model or live hardware."""

import json
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest

from robots.arx5 import prompt_bundle as examples
from robots.arx5.robot_spec import get_robot_spec
from robots.arx5.toolkit import Arx5Toolkit
from rpent.cli.policy import configure_policy, planner_policy
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils import logging as logging_module


def test_stateless_arx5_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    args = Namespace(
        policy_mode="code",
        planner="stateless",
        stateless_backend="api",
        task_language="Locate the cube.",
        arx_only_arm="left",
        output_dir=tmp_path,
        code_timeout_s=600,
        code_max_calls=32,
        no_images=False,
    )
    robot = get_robot_spec()
    config = configure_policy(robot.parse_config(args), args)
    toolkit = Arx5Toolkit(
        clients={},
        snapshots=SimpleNamespace(close=lambda: None),
        molmo=SimpleNamespace(close=lambda: None),
        config=SimpleNamespace(
            arms={
                side: SimpleNamespace(table_from_base=np.eye(4))
                for side in ("left", "right")
            },
            j6_to_tcp_m=(0.12, 0, 0),
            live_observation=SimpleNamespace(enabled=False),
        ),
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    try:
        with planner_policy(toolkit, args, tmp_path, config.prompt_vars) as (
            _,
            variables,
        ):
            prompt = robot.prompts.render("system", variables=variables)
    finally:
        toolkit.close()
    contract, _ = json.JSONDecoder().raw_decode(prompt.split("API REFERENCE: ", 1)[1])
    assert {
        "ground",
        "move_pose",
        "move_delta",
        "move_path",
        "set_gripper",
        "finish",
    } <= set(contract["methods"])
    assert "observe" not in contract["methods"]
    assert "xyz" in contract["returns"]["ground"]
    assert "tool_result" in contract["returns"]["action"]
    assert 'Only command arm="left"' in prompt
    assert args.task_language in prompt
    for snippet in (examples._GROUND, examples._MOVE, examples._GRIPPER):
        assert snippet in prompt
    for invalid in ("task_success", "Original V3 ACT", "result.found", "world_xyz"):
        assert invalid not in prompt
    assert examples.code_system_prompt({"planner": "other"}) is None


@pytest.mark.parametrize(
    "snippet, response, expected",
    [
        (examples._GROUND, {"found": True, "xyz": [0, 0, 0.1]}, {"point": [0, 0, 0.1]}),
        (examples._GROUND, {"found": False}, {"point": None}),
        (
            examples._MOVE,
            {
                "tool_result": {
                    "status": "completed",
                    "ok": True,
                    "goal_reached": True,
                },
                "state": {},
            },
            {"arrived": True},
        ),
        (
            examples._MOVE,
            {"tool_result": {"status": "completed_ik_half_step", "ok": True}},
            {"completed": False, "arrived": False},
        ),
        (
            examples._MOVE,
            {"tool_result": {"ok": True, "goal_reached": False}},
            {"arrived": False},
        ),
        (examples._MOVE, {"error": "arm_disabled"}, {"arrived": False}),
        (
            examples._MOVE,
            {
                "tool_result": {
                    "status": "completed_with_pose_error",
                    "ok": True,
                    "goal_reached": False,
                }
            },
            {"completed": True, "arrived": False},
        ),
        (
            examples._GRIPPER,
            {
                "tool_result": {"ok": True, "status": "stationary_contact"},
                "state": {"arms": {"left": {"gripper_position_rad": 3.8}}},
            },
            {"contact": True, "opening_rad": 3.8},
        ),
        (
            examples._GRIPPER,
            {"tool_result": {"ok": True, "status": "completed"}},
            {"contact": False},
        ),
    ],
)
def test_arx5_examples(snippet, response, expected):
    def reply(**kwargs):
        return response

    scope = {
        "robo": SimpleNamespace(ground=reply, move_delta=reply, set_gripper=reply),
        "arm": "left",
        "delta_m": [0, 0, 0.01],
        "surface_description": "cube top",
    }
    exec(snippet, scope)
    assert {key: scope[key] for key in expected} == expected
