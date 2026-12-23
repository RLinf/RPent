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

"""Opt-in measured DROID pose and gripper checks on a reserved simulator GPU."""

import argparse
import os
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pytest

from robots.robolab import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir

pytestmark = pytest.mark.skipif(
    not os.environ.get("RPENT_ROBOLAB_SIM_PYTHON"),
    reason="set RPENT_ROBOLAB_SIM_PYTHON on a host with RoboLab assets and a reserved GPU",
)


@pytest.fixture
def toolkit(tmp_path):
    init_output_dir(tmp_path)
    spec = get_robot_spec()
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--task",
            "BananaInBowlTask",
            "--seed",
            "0",
            "--policy-backend",
            "none",
            "--sim-python",
            os.environ["RPENT_ROBOLAB_SIM_PYTHON"],
        ]
    )
    args.output_dir, args.memory_dir = tmp_path, None
    spec.validate_args(args)
    config = replace(spec.parse_config(args), use_memory=False)
    events = NullDashboardEventSink()
    with ExitStack() as stack:
        daemons, runtime = spec.init_runtime(args, tmp_path, events, None)
        for daemon in daemons:
            stack.callback(daemon.stop)
        toolkit = get_toolkit(
            runtime_kwargs=runtime, dashboard_events=events, config=config
        )
        stack.callback(toolkit.close)
        yield toolkit


def _act(toolkit, tool, **args):
    before = toolkit.execute_tool("view_env_state", {}).data["state"]
    reply = toolkit.execute_tool(tool, args)
    assert not reply.is_error and not reply.execution_uncertain, reply.data
    assert not reply.data["terminated"] and not reply.data["truncated"]
    motion = reply.data["tool_result"]
    assert motion["ok"] and motion["steps_used"] > 0, motion
    assert motion["final_orientation_error_rad"] <= 0.05
    observed = toolkit.execute_tool("view_env_state", {})
    state = observed.data["state"]
    assert len(observed.images) == 2 and state == reply.data["state"]
    assert state["state_id"] == motion["state_id"]
    assert state["control_steps"] - before["control_steps"] == motion["steps_used"]
    return state, motion


def test_numeric_tcp_round_trip(toolkit):
    initial = toolkit.execute_tool("view_env_state", {}).data["state"]
    xyz = np.asarray(initial["robot"]["eef_position_world_m"])
    offset = [0.0, 0.0, 0.01]
    for tool, args, target in [
        ("move_delta", {"dxyz": offset, "gripper": -1.0}, xyz + offset),
        ("move_pose", {"xyz": xyz.tolist(), "gripper": "hold"}, xyz),
    ]:
        state, _ = _act(toolkit, tool, **args, tol=0.003, max_steps=10)
        actual = state["robot"]["eef_position_world_m"]
        assert np.linalg.norm(target - actual) <= 0.003


def test_gripper_close_and_open(toolkit):
    _act(toolkit, "move_delta", dxyz=[0, 0, 0.03], gripper=-1.0)
    for grip in (1.0, -1.0):
        state, motion = _act(toolkit, "set_gripper", gripper=grip)
        assert motion["settled"] and 6 <= motion["steps_used"] <= 25
        assert motion["retract_count"] == 0 and motion["final_dist_m"] <= 0.012
        assert state["gripper_target_native"] == int(grip > 0)
        angle = state["robot"]["gripper_joint_positions_rad"][0]
        assert angle >= 0.05 if grip > 0 else angle <= 0.01
    state, _ = _act(toolkit, "move_delta", dxyz=[0, 0, -0.01], gripper="hold")
    assert state["gripper_target_native"] == 0
