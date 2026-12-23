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

"""RoboLab observation records, camera labels, and code policy access."""

from __future__ import annotations

from contextlib import closing
from unittest.mock import Mock

import pytest

from robots.robolab.toolkit import RoboLabToolkit
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.stateless.observation import collect_observation
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.utils.logging import init_output_dir
from tests.unit_tests.robots.robolab.test_robolab_contracts import FakeRoboLabEnv
from tests.unit_tests.rpent.planner.stateless.conftest import unsandboxed_worker_command


@pytest.fixture
def toolkit(tmp_path):
    init_output_dir(tmp_path)
    toolkit = RoboLabToolkit(
        env=FakeRoboLabEnv(step_limit=1),
        model=None,
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        output_dir=tmp_path,
    )
    with closing(toolkit):
        yield toolkit


def test_readers_share_the_saved_step_without_querying_the_env(toolkit):
    env = toolkit.env
    env.render_camera = Mock(wraps=env.render_camera)
    env.get_status = Mock(wraps=env.get_status)
    initial = toolkit.execute_tool("view_env_state", {"step": 0})
    observed = toolkit.execute_tool("observe", {})
    assert initial.data["artifacts"] == sorted(toolkit.state.get(0).artifacts)
    assert observed.images == initial.images
    assert observed.images == [
        toolkit.state.load_bytes(name, step=0) for name in ("main.png", "wrist.png")
    ]
    assert observed.data["images"] == [
        {"camera": "main", "robot_camera": "over_shoulder_left_camera"},
        {"camera": "wrist", "robot_camera": "wrist_cam"},
    ]
    toolkit.state.load_bytes = Mock(wraps=toolkit.state.load_bytes)
    status = toolkit.execute_tool("data_state", {})
    assert not status.images
    assert status.data == {
        "step": 0,
        "observation_id": "robolab:0",
        "task_language": env.last_obs["task_descriptions"],
        "terminated": False,
        "truncated": False,
        "state": initial.data["state"],
    }
    assert observed.data == {**status.data, "images": observed.data["images"]}
    status.data["state"]["robot_state"][0] = 1.0
    assert toolkit.execute_tool("data_state", {}).data["state"]["robot_state"][0] == 0.0
    assert len(toolkit.state.records()) == 1
    assert not env.actions
    env.get_status.assert_not_called()
    env.render_camera.assert_not_called()
    toolkit.state.load_bytes.assert_not_called()


def test_stateless_observation_with_pruned_main_image(toolkit, tmp_path):
    toolkit.state.prune_artifacts(("main.png",), step=0, keep_last=0)
    with closing(StatelessCodePolicyTools(toolkit, output_dir=tmp_path)) as code:
        snapshot = collect_observation(code)
        assert snapshot.step_index == 0
        assert snapshot.state["observation_id"] == "robolab:0"
        assert len(snapshot.images) == 1
        assert "wrist (wrist_cam)" in snapshot.images[0].label
        assert snapshot.images[0].data == toolkit.state.load_bytes("wrist.png", step=0)
        assert not collect_observation(code, no_images=True).images
        assert code.finish_result is None


def test_observation_advances_and_preserves_history(toolkit):
    initial = toolkit.execute_tool("view_env_state", {"step": 0})
    toolkit.env.last_obs["states"][0] = 0.5
    toolkit.env.last_obs["main_images"].fill(42)
    toolkit.execute_tool("execute_action", {"values": [0.0] * 8})
    observed = toolkit.execute_tool("observe", {})
    latest = toolkit.execute_tool("view_env_state", {"step": -1})
    assert observed.images == latest.images != initial.images
    assert observed.data["step"] == 1
    assert observed.data["observation_id"] == "robolab:1"
    status = toolkit.execute_tool("data_state", {})
    assert status.data["observation_id"] == observed.data["observation_id"]
    assert status.data["state"] == observed.data["state"]
    assert observed.data["truncated"] and not observed.data["terminated"]
    assert observed.data["state"]["success"] is False
    assert "_finish" not in observed.data
    assert observed.data["state"]["robot_state"][0] == 0.5
    assert toolkit.execute_tool("view_env_state", {"step": 0}) == initial
    assert toolkit.execute_tool("view_env_state", {"step": 2}).is_error
    assert len(toolkit.state.records()) == 2


@pytest.mark.parametrize("policy", [CodePolicyTools, StatelessCodePolicyTools])
def test_code_observation_calls(toolkit, tmp_path, monkeypatch, policy):
    monkeypatch.setattr(
        "rpent.code_policy.runtime.worker_command", unsandboxed_worker_command
    )
    with closing(policy(toolkit, output_dir=tmp_path, max_calls=1)) as code:
        names = {tool.name for tool in code.robot_tools()}
        assert {"data_state", "view_env_state"} <= names
        if policy is StatelessCodePolicyTools:
            assert "observe" not in names
            code.begin_turn(1)
            snapshot = collect_observation(code)
            assert snapshot.state["observation_id"] == "robolab:0"
            assert len(snapshot.images) == 2
            assert code.last_cell_record is None
        else:
            assert "observe" in names
            observed = code.execute_tool("python", {"code": "robo.observe()"})
            assert observed.data["last_tool_result"]["observation_id"] == "robolab:0"
            assert len(observed.images) == 2

        status = code.execute_tool("python", {"code": "robo.data_state()"})
        assert status.data["primitive_call_count"] == 1
        assert status.data["last_tool_result"]["observation_id"] == "robolab:0"
        assert not status.images
        if policy is StatelessCodePolicyTools:
            calls = code.last_cell_record.calls
            assert [call["tool"] for call in calls] == ["data_state"]
            assert collect_observation(code).step_index == 0
        assert len(toolkit.state.records()) == 1
