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
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.libero import robot_spec
from robots.libero.flash.generate import generate_flash_plan
from robots.libero.flash.replay import load, replay, run_flash
from robots.libero.tools import LiberoPrimitives, write_recipe_from_states
from rpent.dashboard.events import NullDashboardEventSink, RunStartedEvent
from rpent.dashboard.state import DashboardState
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, iter_tools


def test_manual_recipe_replays_through_flash_without_provenance_arguments(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)

    class RecordingToolkit(Toolkit):
        def __init__(self, path, sink, memory):
            self.calls = []
            self.primitives = SimpleNamespace(molmo_client=object())
            super().__init__(dashboard_events=sink, state=EnvState(path), memory=memory)
            self.add_tool(LiberoPrimitives.release.with_handler(self.release))
            with self.state.record_step(state={}):
                pass

        def release(self, **arguments):
            self.calls.append(arguments)
            return ToolResult(data={"released": True})

        def get_env_state(self, *, command, result, elapsed_s):
            with self.state.record_step(
                state={},
                command=command,
                result=result,
                elapsed_s=elapsed_s,
                terminated=result.get("released", False),
            ):
                pass
            return ToolResult(data={"terminated": self.solved()})

        def solved(self):
            return self.state.latest_record().terminated

    spec = robot_spec.get_robot_spec().resolve_dashboard(argparse.Namespace())
    dashboard = DashboardState(output_dir=tmp_path / "dashboard", dashboard_spec=spec)
    dashboard.shared_services_ready()
    dashboard.submit_input("/rpent-task libero_goal_task 0 1")
    assert dashboard.wait_for_task(timeout=0) is not None
    dashboard.emit(RunStartedEvent())
    memory = MemoryManager(tmp_path / "memory")
    recording = RecordingToolkit(tmp_path / "recording", dashboard, memory)
    dashboard.bind_toolkit(recording)
    dashboard.set_planner_activity("idle", accepting_input=True)
    try:
        result = dashboard.execute_primitive("release", {"max_steps": 2})
        assert not result.is_error
        assert recording.state.latest_record().command == {
            "action": "release",
            "max_steps": 2,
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
        generate_flash_plan(audit, recipe, memory.root / "task_card")
    finally:
        dashboard.unbind_toolkit(recording)
        recording.close()

    replay = RecordingToolkit(tmp_path / "replay", dashboard, memory)
    try:
        result = run_flash(replay, tag)
        assert result["done"] and result["plan"] == 1 and result["anchors"] == 0
        assert replay.calls == [{"max_steps": 2}]
    finally:
        replay.close()


class MotionEnv:
    """Native OSC (0.5 rad/action) and camera boundary for real primitives."""

    return_all_frames = False

    def __init__(self):
        self.xyz = np.zeros(3)
        self.rotation = Rotation.from_euler("x", np.pi)
        self.terminated = self.truncated = False
        self.actions = []
        self.last_obs = self.observation()

    def observation(self):
        return {
            "states": np.concatenate((self.xyz, np.zeros(3), [0.02, -0.02])),
            "main_images": np.zeros((128, 128, 3), dtype=np.uint8),
        }

    def raw_obs(self):
        return {
            "robot0_eef_pos": self.xyz.copy(),
            "robot0_eef_quat": self.rotation.as_quat(),
            "robot0_gripper_qpos": np.array([0.02, -0.02]),
        }

    def get_task_language(self):
        return "pick up the bowl"

    def step(self, action):
        self.actions.append(action.copy())
        self.xyz += action[:3] * 0.05
        self.rotation = Rotation.from_rotvec(action[3:6] * 0.5) * self.rotation
        self.last_obs = self.observation()
        return self.last_obs, 0, False, False, {}

    def chunk_step(self, actions, *, return_all_frames=False):
        observations = [self.step(action)[0] for action in actions]
        return (
            observations if return_all_frames else observations[-1],
            0,
            False,
            False,
            {},
        )


class FailedGraspModel:
    def predict(self, observation, *, options):
        # A failed grasp leaves the wrist away from the approach target.
        return np.array([[0.4, 0, 0, 0, 0.2, 0, 1]], dtype=np.float32)


class MotionToolkit(Toolkit):
    def __init__(self, path):
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=EnvState(path), memory=None
        )
        self.env = MotionEnv()
        self.primitives = LiberoPrimitives(
            self.env, FailedGraspModel(), None, self.raise_if_cancelled
        )
        self.primitives.set_obs(self.env.last_obs)
        self.primitives.start_recording()
        for definition in iter_tools(self.primitives):
            self.add_tool(definition)
        with self.state.record_step(state=self.env.raw_obs()):
            pass
        self.captures = 0

    def get_env_state(self, *, command, result, elapsed_s):
        self.captures += 1
        with self.state.record_step(
            state=self.env.raw_obs(),
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        ) as step:
            self.state.save(
                "wrist_high.png", np.zeros((128, 128, 3), np.uint8), step=step
            )
            world = np.empty((128, 128, 3), dtype=np.float32)
            world[:] = self.env.xyz + [0.0431, -0.0029, 0.1]
            self.state.save("wrist_world_high.npz", world, step=step)
        # Motion receipts are in StepRecord, not necessarily the response root.
        return ToolResult(data={"observation": self.state.latest_step})

    def solved(self):
        return False


@pytest.fixture
def motion_toolkit(tmp_path, monkeypatch):
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    toolkit = MotionToolkit(tmp_path / "state")
    try:
        yield toolkit
    finally:
        toolkit.close()


@pytest.mark.parametrize(
    "arguments,action_count", [({}, 5), ({"steps": 5}, 5), ({"steps": 0}, 0)]
)
def test_recorded_default_gripper_replays_through_flash(
    tmp_path, motion_toolkit, arguments, action_count
):
    recording = MotionToolkit(tmp_path / "recording")
    try:
        result = recording.execute_tool("set_gripper", arguments)
        assert not result.is_error
        command = {"action": "set_gripper", **arguments}
        assert recording.state.latest_record().command == command
        with recording.state.record_step(
            state=recording.env.raw_obs(), terminated=True
        ):
            pass
        tag = "goal_task_t0_s1"
        recipe = tmp_path / write_recipe_from_states(
            recording.state, tag, output_dir=tmp_path
        )
        assert [json.loads(line) for line in recipe.read_text().splitlines()] == [
            command
        ]
        audit = tmp_path / f"{tag}.json"
        audit.write_text(
            json.dumps({"libero_terminated": True, "task_language": "open the gripper"})
        )
        generate_flash_plan(audit, recipe, tmp_path / "plan")
    finally:
        recording.close()

    program = load(tmp_path / "plan", "goal_task_t0")
    assert program["plan"] == [{"action": "set_gripper", "arguments": arguments}]
    molmo = SimpleNamespace(
        ground=lambda image, query: SimpleNamespace(found=True, point_xy=(64, 64))
    )
    replay(motion_toolkit, molmo, program)
    assert motion_toolkit.captures == 1
    assert motion_toolkit.state.latest_record().command == command
    assert len(motion_toolkit.env.actions) == action_count
    assert all(action[6] == -1 for action in motion_toolkit.env.actions)


@pytest.mark.parametrize(
    "orientation",
    [
        {"target_yaw": 0.3},
        {
            "quaternion_xyzw": (
                Rotation.from_euler("z", 0.3) * Rotation.from_euler("x", np.pi)
            )
            .as_quat()
            .tolist()
        },
    ],
)
def test_rotation_only_pose_is_executed_and_captured_once(motion_toolkit, orientation):
    arguments = {**orientation, "gripper": "hold"}
    reference_env = MotionEnv()
    reference = LiberoPrimitives(reference_env, None, None, lambda: None)
    reference.set_obs(reference_env.last_obs)
    expected = reference.move_pose([0, 0, 0], **arguments).data
    result = replay(
        motion_toolkit,
        None,
        {
            "plan": [
                {
                    "action": "move_pose",
                    "arguments": arguments,
                }
            ],
            "reference": {},
            "locator_of": {},
        },
    )
    record = motion_toolkit.state.latest_record()
    assert not result["done"]
    assert motion_toolkit.captures == 1
    assert record.command["action"] == "move_pose"
    assert record.result == expected
    np.testing.assert_allclose(motion_toolkit.env.actions, reference_env.actions)
    assert record.result["target_xyz"] == [0, 0, 0]
    if "quaternion_xyzw" in orientation:
        assert record.result["reached"]
        assert record.result["final_yaw"] == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize(
    "arguments,retry_name",
    [
        ({"dxyz": [0.03, 0, 0]}, "move_to"),
        (
            {
                "dxyz": [0.03, 0, 0],
                "rotation_vector_world": [0.2, -0.1, 0.1],
                "ori_tol": 0.001,
            },
            "move_pose",
        ),
    ],
)
def test_relative_approach_retries_keep_the_first_absolute_target(
    motion_toolkit, arguments, retry_name
):
    replay(
        motion_toolkit,
        None,
        {
            "plan": [
                {"action": "move_delta", "arguments": arguments},
                {
                    "action": "pi0_pick",
                    "arguments": {"prompt": "pick up the bowl", "max_chunks": 1},
                },
            ],
            "reference": {},
            "locator_of": {},
        },
    )
    assert motion_toolkit.captures == 6
    records = [motion_toolkit.state.get(step) for step in (1, 3, 5)]
    assert [record.command["action"] for record in records] == [
        "move_delta",
        retry_name,
        retry_name,
    ]
    for record in records:
        assert record.result["reached"]
        np.testing.assert_allclose(record.result["target_xyz"], [0.03, 0, 0])
    for record in records[1:]:
        assert "dxyz" not in record.command
        assert "rotation_vector_world" not in record.command
        assert record.command["gripper"] == "hold"
        if retry_name == "move_pose":
            np.testing.assert_allclose(
                record.command["quaternion_xyzw"],
                records[0].result["target_quaternion_xyzw"],
            )


@pytest.mark.parametrize("gripper", ["hold", 0])
@pytest.mark.parametrize(
    "open_action,open_arguments",
    [
        ("move_to", {"xyz": [0.13, 0, 0], "gripper": -1}),
        ("rotate_wrist", {"delta_yaw": 0.2, "gripper": -1}),
        ("rotate_pitch", {"delta_pitch": 0.2, "gripper": -1}),
    ],
)
def test_hold_uses_known_gripper_state_for_carry_offset(
    motion_toolkit, gripper, open_action, open_arguments
):
    molmo = SimpleNamespace(
        ground=lambda image, query: SimpleNamespace(found=True, point_xy=(64, 64))
    )
    replay(
        motion_toolkit,
        molmo,
        {
            "plan": [
                {"action": "set_gripper", "arguments": {"gripper": 1, "steps": 1}},
                {
                    "action": "move_to",
                    "arguments": {"xyz": [0.12, 0, 0], "gripper": gripper},
                },
                {
                    "action": open_action,
                    "arguments": open_arguments,
                },
                {
                    "action": "move_to",
                    "arguments": {"xyz": [0.14, 0, 0], "gripper": gripper},
                },
            ],
            "reference": {},
            "locator_of": {},
        },
    )
    assert motion_toolkit.state.get(2).command["xyz"][0] == pytest.approx(0.10)
    assert motion_toolkit.state.get(4).command["xyz"][0] == pytest.approx(0.14)


@pytest.mark.parametrize("gripper", ["hold", 0])
@pytest.mark.parametrize(
    "initial_gripper,arguments,target_x",
    [
        (1, {"gripper": -1, "steps": 0}, 0.10),
        (1, {"gripper": -1, "steps": -1}, 0.10),
        (-1, {"gripper": 1, "steps": 0}, 0.12),
        (-1, {"gripper": 1, "steps": -1}, 0.12),
        (1, {"gripper": -1, "steps": 1}, 0.12),
        (-1, {"gripper": 1, "steps": 1}, 0.10),
        (1, {"gripper": 0, "steps": 1}, 0.10),
        (-1, {"gripper": 0, "steps": 1}, 0.12),
        (1, {}, 0.12),
        (1, {"steps": 0}, 0.10),
    ],
)
def test_set_gripper_updates_hold_state_only_after_an_action(
    motion_toolkit, gripper, initial_gripper, arguments, target_x
):
    molmo = SimpleNamespace(
        ground=lambda image, query: SimpleNamespace(found=True, point_xy=(64, 64))
    )
    replay(
        motion_toolkit,
        molmo,
        {
            "plan": [
                {
                    "action": "set_gripper",
                    "arguments": {"gripper": initial_gripper, "steps": 1},
                },
                {"action": "set_gripper", "arguments": arguments},
                {
                    "action": "move_to",
                    "arguments": {"xyz": [0.12, 0, 0], "gripper": gripper},
                },
            ],
            "reference": {},
            "locator_of": {},
        },
    )
    assert motion_toolkit.state.get(3).command["xyz"][0] == pytest.approx(target_x)


@pytest.mark.parametrize("gripper", ["hold", 0])
@pytest.mark.parametrize(
    "rotation,delta_name",
    [("rotate_wrist", "delta_yaw"), ("rotate_pitch", "delta_pitch")],
)
@pytest.mark.parametrize(
    "delta,max_steps,executed_steps",
    [(0.0, 40, 0), (0.01, 40, 0), (0.2, 1, 1)],
)
def test_rotation_updates_hold_state_only_after_an_action(
    motion_toolkit, gripper, rotation, delta_name, delta, max_steps, executed_steps
):
    molmo = SimpleNamespace(
        ground=lambda image, query: SimpleNamespace(found=True, point_xy=(64, 64))
    )
    replay(
        motion_toolkit,
        molmo,
        {
            "plan": [
                {"action": "set_gripper", "arguments": {"gripper": 1, "steps": 1}},
                {
                    "action": rotation,
                    "arguments": {
                        delta_name: delta,
                        "gripper": -1,
                        "max_steps": max_steps,
                    },
                },
                {
                    "action": "move_to",
                    "arguments": {"xyz": [0.12, 0, 0], "gripper": gripper},
                },
            ],
            "reference": {},
            "locator_of": {},
        },
    )
    assert motion_toolkit.state.get(2).result["steps_used"] == 1
    assert sum(action[6] < 0 for action in motion_toolkit.env.actions) == executed_steps
    assert motion_toolkit.primitives.recorded_frame_count() == len(
        motion_toolkit.env.actions
    )
    target_x = 0.12 if executed_steps else 0.10
    assert motion_toolkit.state.get(3).command["xyz"][0] == pytest.approx(target_x)


def test_flash_generation_retains_relative_and_rotation_only_commands(tmp_path):
    tag = "goal_task_t0_s1"
    audit = tmp_path / f"{tag}.json"
    audit.write_text(
        json.dumps({"libero_terminated": True, "task_language": "open the top drawer"})
    )
    recipe = tmp_path / f"{tag}_recipe.jsonl"
    commands = [
        {"action": "move_delta", "dxyz": [0, 0, 0.03]},
        {"action": "move_pose", "quaternion_xyzw": [1, 0, 0, 0], "gripper": "hold"},
    ]
    recipe.write_text("\n".join(json.dumps(command) for command in commands))
    output = tmp_path / "plan"
    generate_flash_plan(audit, recipe, output)
    plan = json.loads(next(output.glob("*_plan.json")).read_text())["plan"]
    assert [entry["action"] for entry in plan] == ["move_delta", "move_pose"]
    assert plan[0]["arguments"]["dxyz"] == [0, 0, 0.03]
    assert plan[1]["arguments"]["quaternion_xyzw"] == [1, 0, 0, 0]
    assert all("anchor" not in entry for entry in plan)
