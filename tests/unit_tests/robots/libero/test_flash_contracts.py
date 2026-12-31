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

"""Dashboard primitive traces remain valid inputs to LIBERO Flash replay."""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.libero import robot_spec
from robots.libero.flash.generate import generate_flash_plan
from robots.libero.flash.replay import replay, run_flash
from robots.libero.tools import LiberoPrimitives, write_recipe_from_states
from rpent.dashboard.events import NullDashboardEventSink, RunStartedEvent
from rpent.dashboard.state import DashboardState
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, iter_tools
from tests.unit_tests.robots.libero.test_motion_contracts import PoseMotionEnv


class FlashEnv(PoseMotionEnv):
    finish_on_open = False

    def observation(self):
        return {
            **super().observation(),
            "main_images": np.zeros((128, 128, 3), np.uint8),
        }

    def step(self, action):
        if self.finish_on_open and action[6] < 0:
            self.terminal = "terminated"
        return super().step(action)

    def chunk_step(self, actions, *, return_all_frames):
        observations = [self.step(action)[0] for action in actions]
        frames = observations if return_all_frames else observations[-1]
        return frames, 0, False, False, {}


class FailedGraspModel:
    def predict(self, observation, *, options):
        # A failed grasp moves the wrist away from the approach pose.
        return np.array([[0.4, 0, 0, 0, 0.2, 0, 1]], dtype=np.float32)


class RecordingToolkit(Toolkit):
    def __init__(self, path, sink, memory=None):
        super().__init__(dashboard_events=sink, state=EnvState(path), memory=memory)
        self.env = FlashEnv()
        self.primitives = LiberoPrimitives(
            self.env,
            FailedGraspModel(),
            None,
            self.raise_if_cancelled,
            molmo_client=object(),
        )
        self.primitives.set_obs(self.env.last_obs)
        self.primitives.start_recording()
        for definition in iter_tools(self.primitives):
            self.add_tool(definition)
        with self.state.record_step(state=self.env.raw_obs()):
            pass

    def get_env_state(self, *, command, result, elapsed_s):
        with self.state.record_step(
            state=self.env.raw_obs(),
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            terminated=self.env.terminated,
        ) as step:
            if command["action"] == "set_gripper":
                # The held object is 2 cm ahead of the wrist after parallax correction.
                depth = np.full((128, 128), 0.1, np.float32)
                pose = np.eye(4, dtype=np.float64)
                pose[:3, 3] = self.env.xyz + [0.0431, -0.0029, 0.0]
                self.state.save(
                    "wrist_high.png", self.env.last_obs["main_images"], step=step
                )
                self.state.save("wrist_depth_high.npy", depth, step=step)
                self.state.save(
                    "wrist_metadata_high.json",
                    {
                        "height": 128,
                        "width": 128,
                        "intrinsic_K": [
                            [1e6, 0.0, 0.0],
                            [0.0, 1e6, 0.0],
                            [0.0, 0.0, 1.0],
                        ],
                        "extrinsic_cam2world": pose.tolist(),
                    },
                    step=step,
                )
        return ToolResult(data={"terminated": self.solved()})

    def solved(self):
        return self.state.latest_record().terminated


def test_manual_recipe_replays_through_flash_without_provenance_arguments(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    spec = robot_spec.get_robot_spec().resolve_dashboard(argparse.Namespace())
    dashboard = DashboardState(output_dir=tmp_path / "dashboard", dashboard_spec=spec)
    dashboard.shared_services_ready()
    dashboard.submit_input("/rpent-task libero_goal_task 0 1")
    assert dashboard.wait_for_task(timeout=0) is not None
    dashboard.emit(RunStartedEvent())
    memory = MemoryManager(tmp_path / "memory")
    recording = RecordingToolkit(tmp_path / "recording", dashboard, memory)
    recording.env.finish_on_open = True
    dashboard.bind_toolkit(recording)
    dashboard.set_planner_activity("idle", accepting_input=True)
    rotation = Rotation.from_euler("xz", [np.pi, 0.2])
    commands = [
        ("move_delta", {"dxyz": [0.03, 0, 0]}),
        (
            "move_pose",
            {"quaternion_xyzw": rotation.as_quat().tolist(), "gripper": "hold"},
        ),
        ("release", {"max_steps": 2}),
    ]
    try:
        for name, arguments in commands:
            result = dashboard.execute_primitive(name, arguments)
            assert not result.is_error
            assert recording.state.latest_record().command == {
                "action": name,
                **arguments,
            }
        tag = "goal_task_t0_s1"
        recipe = tmp_path / write_recipe_from_states(
            recording.state, tag, output_dir=tmp_path
        )
        audit = tmp_path / f"{tag}.json"
        audit.write_text(
            json.dumps(
                {"libero_terminated": True, "task_language": "open the top drawer"}
            )
        )
        plans = memory.root / "task_card"
        generate_flash_plan(audit, recipe, plans)
        trace = (plans / "goal_task_t0_trace.md").read_text()
        assert "Anchored waypoints: 0/0" in trace
    finally:
        dashboard.unbind_toolkit(recording)
        recording.close()

    with closing(RecordingToolkit(tmp_path / "replay", dashboard, memory)) as player:
        player.env.finish_on_open = True
        result = run_flash(player, tag)
        assert result["done"] and result["anchors"] == 0
        assert result["plan"] == len(commands)
        records = player.state.records()[1:]
        assert [step.command for step in records] == [
            {"action": name, **arguments} for name, arguments in commands
        ]
        assert all(step.result["reached"] for step in records[:2])
        np.testing.assert_allclose(player.env.xyz, [0.03, 0, 0])
        assert (rotation * player.env.rotation.inv()).magnitude() < 0.05


@pytest.fixture
def motion_toolkit(tmp_path, monkeypatch):
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    with closing(RecordingToolkit(tmp_path / "state", NullDashboardEventSink())) as tk:
        yield tk


@pytest.mark.parametrize(
    "rotation,retry",
    [({}, "move_to"), ({"rotation_vector_world": [0.2, -0.1, 0.1]}, "move_pose")],
)
def test_relative_approach_retries_keep_the_first_absolute_target(
    motion_toolkit, rotation, retry
):
    plan = [
        {"action": "move_delta", "arguments": {"dxyz": [0.03, 0, 0], **rotation}},
        {
            "action": "pi0_pick",
            "arguments": {"prompt": "pick up the bowl", "max_chunks": 1},
        },
    ]
    replay(motion_toolkit, None, {"plan": plan, "reference": {}, "locator_of": {}})
    first, *rest = motion_toolkit.state.records()[1:]
    retries = [step for step in rest if step.command["action"] != "pi0_pick"]
    assert first.command["action"] == "move_delta" and first.result["reached"]
    assert retries
    for step in retries:
        assert step.command["action"] == retry and step.result["reached"]
        assert step.command["gripper"] == "hold"
        np.testing.assert_allclose(step.command["xyz"], first.result["target_xyz"])
        if rotation:
            np.testing.assert_allclose(
                step.command["quaternion_xyzw"], first.result["target_quaternion_xyzw"]
            )


@pytest.mark.parametrize(
    "action,arguments,gripper,target_x",
    [
        ("set_gripper", {"gripper": -1, "steps": 0}, "hold", 0.10),
        ("set_gripper", {"gripper": 0, "steps": 1}, "hold", 0.10),
        ("set_gripper", {}, "hold", 0.12),
        ("move_to", {"xyz": [0.02, 0, 0], "gripper": -1}, 0, 0.12),
        ("rotate_wrist", {"delta_yaw": 0, "gripper": -1}, 0, 0.10),
        (
            "rotate_pitch",
            {"delta_pitch": 0.2, "gripper": -1, "max_steps": 1},
            "hold",
            0.12,
        ),
    ],
)
def test_flash_applies_carry_offset_only_while_gripper_stays_closed(
    motion_toolkit, action, arguments, gripper, target_x
):
    molmo = SimpleNamespace(
        ground=lambda image, query: SimpleNamespace(found=True, point_xy=(64, 64))
    )
    plan = [
        {"action": "set_gripper", "arguments": {"gripper": 1, "steps": 1}},
        {"action": action, "arguments": arguments},
        {"action": "move_to", "arguments": {"xyz": [0.12, 0, 0], "gripper": gripper}},
    ]
    replay(motion_toolkit, molmo, {"plan": plan, "reference": {}, "locator_of": {}})
    carry = motion_toolkit.state.latest_record().command
    assert carry["xyz"][0] == pytest.approx(target_x)
