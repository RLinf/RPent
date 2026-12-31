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

"""Offline Franka primitive and state-capture tests."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from robots.franka.perception import back_project, load_calibration_bundle
from robots.franka.robot_spec import get_robot_spec
from robots.franka.runtime_config import (
    set_robot_config_path,
    validate_calibration_sources,
)
from robots.franka.toolkit import FrankaToolkit
from robots.franka.tools import (
    FrankaActionModelDriver,
    FrankaPrimitives,
    coerce_vec3,
    dump_state,
    view_camera_meta,
    view_env_state,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools.robot.capabilities import ActionModelDriver
from rpent.tools.toolkit import ToolCancelled
from rpent.utils import logging as logging_module
from rpent.utils.config import get_repo_root


class FakeEnv:
    def __init__(self) -> None:
        self.moves: list[np.ndarray] = []
        self.rotations: list[np.ndarray] = []
        self.gripper_open = True
        self.grippers: list[bool] = []
        self.chunks: list[np.ndarray] = []
        self.observation_calls = 0

    def reset(self):
        return {"ok": True}

    def move_delta(self, value):
        self.moves.append(np.asarray(value))
        return {"ok": True}

    def rotate_delta(self, value):
        self.rotations.append(np.asarray(value))
        return {"ok": True}

    def set_gripper(self, *, open: bool):
        self.grippers.append(open)
        self.gripper_open = open
        return {"ok": True, "open": open}

    def _obs(self):
        return {
            "main_images": np.zeros((8, 8, 3), dtype=np.uint8),
            "extra_view_images": np.ones((1, 8, 8, 3), dtype=np.uint8),
            "main_depths": np.ones((8, 8), dtype=np.float32),
            "extra_view_depths": np.ones((1, 8, 8), dtype=np.float32) * 2,
            "states": np.zeros(8, dtype=np.float32),
        }

    def get_observation(self):
        self.observation_calls += 1
        return self._obs()

    def get_robot_state(self):
        return {"tcp_pose": [0.5, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]}

    def get_camera_meta(self):
        return {"depth_unit": "m", "cameras": {"wrist_1": {"fx": 100.0}}}

    def chunk_step(self, actions):
        self.chunks.append(np.asarray(actions))
        return {"terminated": False, "truncated": False, "observation": self._obs()}


class FakeModel:
    def predict(self, observation):
        assert observation["task_descriptions"] == "pick up the cube"
        return np.zeros((2, 7), dtype=np.float32)


def _primitives(env: FakeEnv, *, model=None, check_cancelled=lambda: None):
    return FrankaPrimitives(
        env=env,
        model=model,
        task_description="default task",
        check_cancelled=check_cancelled,
    )


def test_vec3_validation_and_motion_forwarding():
    env = FakeEnv()
    primitives = _primitives(env)

    primitives.move_delta([0.01, 0.0, -0.02])
    primitives.rotate_delta([0.0, 0.0, 0.1])

    np.testing.assert_allclose(env.moves[0], [0.01, 0.0, -0.02])
    np.testing.assert_allclose(env.rotations[0], [0.0, 0.0, 0.1])
    with pytest.raises(ValueError, match="exactly 3"):
        coerce_vec3([1.0, 2.0], name="delta")


@pytest.mark.parametrize("flags", [{}, {"aborted": True}, {"interrupted": True}])
def test_gripper_error_preserves_environment_payload(monkeypatch, flags):
    env = FakeEnv()
    expected = {"ok": False, "error": "gripper blocked", **flags}
    payload = expected.copy()
    monkeypatch.setattr(env, "set_gripper", lambda **kwargs: payload)

    result = _primitives(env).close_gripper()

    assert result.is_error
    assert result.to_dict() == expected
    assert payload == expected


def test_dump_state_saves_canonical_rgbd_artifacts(tmp_path: Path):
    env = FakeEnv()
    primitives = _primitives(env)
    state = EnvState(tmp_path)

    record = dump_state(
        primitives,
        state,
        command={"action": "move_delta"},
        result={"ok": True},
        elapsed_s=0.2,
    )

    assert record.artifacts == {
        "camera.png",
        "camera_depth.npy",
        "camera_meta.json",
        "wrist.png",
        "wrist_depth.npy",
    }
    output_native = view_env_state(state=state)
    assert output_native.images == [
        state.load_bytes("camera.png"),
        state.load_bytes("wrist.png"),
    ]
    assert view_camera_meta(state=state).data["camera_meta"]["depth_unit"] == "m"


def test_vla_grasp_runs_bounded_chunks():
    env = FakeEnv()
    primitives = _primitives(env, model=FakeModel())
    provider = primitives.make_vla_grasp_provider()
    (vla_grasp_tool,) = provider.tools()

    result_native = vla_grasp_tool(prompt="pick up the cube", max_chunks=3)
    result = result_native.data

    assert result["ok"] is True
    assert result["chunks_executed"] == 3
    assert result["last_chunk"] is not None
    assert "robot_state" in result
    assert len(env.chunks) == 3
    # Obs is fetched once, then threaded from each chunk_step result.
    assert env.observation_calls == 1


def test_franka_action_model_driver_contract_and_reset(monkeypatch):
    env = FakeEnv()
    driver = FrankaActionModelDriver(env)
    assert isinstance(driver, ActionModelDriver)

    obs1 = driver.get_policy_observation()
    assert env.observation_calls == 1
    assert "states" in obs1

    outcome = driver.execute_action_chunk(np.zeros((2, 7), dtype=np.float32))
    assert outcome.steps_executed == 2
    assert outcome.terminated is False
    assert outcome.truncated is False
    assert driver.last_chunk is not None
    assert driver.episode_state().done is False

    # Next observation reuses chunk_step's cached observation once.
    driver.get_policy_observation()
    assert env.observation_calls == 1
    driver.get_policy_observation()
    assert env.observation_calls == 2

    # Termination flags propagate from chunk_step and clear on reset_rollout().
    monkeypatch.setattr(
        env,
        "chunk_step",
        lambda actions: {"terminated": True, "truncated": False, "observation": None},
    )
    end_outcome = driver.execute_action_chunk([[0.0] * 7])
    assert end_outcome.steps_executed == 1
    assert end_outcome.terminated is True
    assert driver.episode_state().terminated is True

    driver.reset_rollout()
    assert driver.last_chunk is None
    assert driver.episode_state().done is False


def test_vla_grasp_provider_validates_prompt_and_resets_between_calls():
    env = FakeEnv()
    primitives = _primitives(env, model=FakeModel())
    (vla_grasp_tool,) = primitives.make_vla_grasp_provider().tools()

    with pytest.raises(ValueError, match="prompt must be non-empty"):
        vla_grasp_tool(prompt="   ", max_chunks=2)

    assert (
        vla_grasp_tool(prompt="pick up the cube", max_chunks=2).data["chunks_executed"]
        == 2
    )
    assert env.observation_calls == 1

    # A second invocation clears the cached observation so it fetches fresh obs.
    assert (
        vla_grasp_tool(prompt="pick up the cube", max_chunks=1).data["chunks_executed"]
        == 1
    )
    assert env.observation_calls == 2


def test_franka_toolkit_mounts_vla_grasp_only_with_model(
    franka_recording, tmp_path, monkeypatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    env = FakeEnv()

    with closing(
        FrankaToolkit(
            runtime_kwargs={"env": env, "model": None, "task_description": "grasp"},
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            state_output_dir=tmp_path / "no_model",
        )
    ) as toolkit_without_model:
        assert "vla_grasp" not in {t.name for t in toolkit_without_model.list_tools()}

    with closing(
        FrankaToolkit(
            runtime_kwargs={
                "env": env,
                "model": FakeModel(),
                "task_description": "grasp",
            },
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            state_output_dir=tmp_path / "with_model",
        )
    ) as toolkit_with_model:
        assert "vla_grasp" in {t.name for t in toolkit_with_model.list_tools()}
        env.observation_calls = 0
        bad = toolkit_with_model.execute_tool(
            "vla_grasp", {"prompt": "   ", "max_chunks": 2}
        )
        assert bad.is_error
        assert env.observation_calls == 0

        res = toolkit_with_model.execute_tool(
            "vla_grasp", {"prompt": "pick up the cube", "max_chunks": 2}
        )
        assert not res.is_error
        assert "tool_result" not in res.data
        assert res.data["result"]["chunks_executed"] == 2
        assert res.data["result"]["ok"] is True
        # 1 observation for chunk 1 (chunk 2 reuses chunk_step obs) + 1 for dump_state.
        assert env.observation_calls == 2


def test_back_project_reads_rpent_state_artifacts(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    state = EnvState(tmp_path)
    with state.record_step(
        state={"raw_base_state": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]}}
    ) as step:
        state.save("wrist_depth.npy", np.full((4, 4), 0.5), step=step)
        state.save(
            "camera_meta.json",
            {
                "observation_camera_map": {"main": "wrist_cam"},
                "cameras": {
                    "wrist_cam": {"intrinsic_K": [[100, 0, 2], [0, 100, 2], [0, 0, 1]]}
                },
            },
            step=step,
        )

    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        f"    external: {fixtures / 'fr3_external_apriltag_eye_on_base.yaml'}\n"
        f"    wrist: {fixtures / 'fr3_wrist_apriltag_ee_eye_on_hand.yaml'}\n"
    )
    set_robot_config_path(config)
    try:
        result_native = back_project(row=2, col=2, camera="wrist", state=state)
        result = result_native.data
    finally:
        set_robot_config_path(None)

    assert result["coordinate_frame"] == "franka_base"
    assert result["depth_m"] == 0.5
    assert len(result["point_base"]) == 3


def test_load_calibration_bundle_reads_easy_handeye_yamls(tmp_path: Path):
    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        f"    external: {fixtures / 'fr3_external_apriltag_eye_on_base.yaml'}\n"
        f"    wrist: {fixtures / 'fr3_wrist_apriltag_ee_eye_on_hand.yaml'}\n"
    )
    set_robot_config_path(config)
    try:
        bundle = load_calibration_bundle()
    finally:
        set_robot_config_path(None)

    assert bundle["external"]["eye_on_hand"] is False
    assert bundle["external"]["base_frame"] == "fr3_link0"
    assert bundle["wrist"]["eye_on_hand"] is True
    assert bundle["wrist"]["base_frame"] == "fr3_EE"
    # The normalized matrix carries the easy_handeye wrist translation.
    assert bundle["wrist"]["matrix"][:3, 3] == pytest.approx(
        [0.06531670324255999, 0.02759950864247399, -0.1809718238822886]
    )


def test_validate_calibration_sources_accepts_configured_yamls(tmp_path: Path):
    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        f"    external: {fixtures / 'fr3_external_apriltag_eye_on_base.yaml'}\n"
        f"    wrist: {fixtures / 'fr3_wrist_apriltag_ee_eye_on_hand.yaml'}\n"
    )
    set_robot_config_path(config)
    try:
        validate_calibration_sources()
    finally:
        set_robot_config_path(None)


def test_validate_calibration_sources_rejects_missing_yaml(tmp_path: Path):
    config = tmp_path / "robot_config.yaml"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        "    external: /nonexistent/fr3_external_apriltag_eye_on_base.yaml\n"
    )
    set_robot_config_path(config)
    try:
        with pytest.raises(ValueError, match="easy_handeye"):
            validate_calibration_sources()
    finally:
        set_robot_config_path(None)


def test_gripper_wrappers_and_matching_arguments_dispatch_once():
    env = FakeEnv()
    primitives = _primitives(env)
    assert not primitives.open_gripper().is_error
    assert not primitives.close_gripper().is_error
    assert not primitives.set_gripper(open=True, mode="open").is_error
    assert not primitives.set_gripper(mode="close").is_error
    assert env.grippers == [True, False, True, False]


@pytest.mark.parametrize(
    "arguments,message",
    [
        ({}, "requires either"),
        ({"open": False, "mode": "open"}, "disagree"),
        ({"mode": "grasp"}, "mode must"),
        ({"open": "false"}, "boolean"),
    ],
)
def test_invalid_gripper_command_never_reaches_environment(arguments, message):
    env = FakeEnv()
    with pytest.raises(ValueError, match=message):
        _primitives(env).set_gripper(**arguments)
    assert not env.grippers


@pytest.mark.parametrize(
    "expected_calls", [[], [True]], ids=["before-rpc", "during-rpc"]
)
def test_gripper_cancellation_propagates(monkeypatch, expected_calls):
    env = FakeEnv()

    def abort(*, open):
        env.grippers.append(open)
        return {"aborted": True}

    def check_cancelled():
        if env.grippers == expected_calls:
            raise ToolCancelled("cancelled")

    monkeypatch.setattr(env, "set_gripper", abort)
    with pytest.raises(ToolCancelled):
        _primitives(env, check_cancelled=check_cancelled).set_gripper(open=True)
    assert env.grippers == expected_calls


def test_gripper_timeout_is_error_without_mutating_payload(monkeypatch):
    env = FakeEnv()
    payload = {"ok": False, "steps_used": 4, "target_gripper_open": False}
    monkeypatch.setattr(env, "set_gripper", lambda **_: payload)
    result = _primitives(env).set_gripper(mode="close")
    assert result.is_error
    assert result.data == {**payload, "error": "Franka did not confirm gripper arrival"}
    assert "error" not in payload


@pytest.fixture
def gripper_toolkit(franka_recording, tmp_path, monkeypatch):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    env = FakeEnv()
    toolkit = FrankaToolkit(
        runtime_kwargs={"env": env, "task_description": "grasp"},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "toolkit",
    )
    with closing(toolkit):
        yield toolkit, env


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"open": None, "mode": None},
        {"open": False, "mode": "open"},
        {"mode": "grasp"},
    ],
)
def test_bad_gripper_arguments_do_not_start_a_step(gripper_toolkit, arguments):
    toolkit, env = gripper_toolkit
    initial = toolkit.state.latest_step
    observations = env.observation_calls
    result = toolkit.execute_tool("set_gripper", arguments)

    assert result.is_error and not result.execution_uncertain
    assert toolkit.tool_calls_used == 0
    assert toolkit.state.latest_step == initial
    assert env.observation_calls == observations
    assert not env.grippers


@pytest.mark.parametrize("flag", ["aborted", "interrupted"])
def test_gripper_stop_is_reported_to_planner(gripper_toolkit, monkeypatch, flag):
    toolkit, env = gripper_toolkit
    payload = {"ok": False, flag: True}
    monkeypatch.setattr(env, "set_gripper", lambda **_: payload)

    result = toolkit.execute_tool("set_gripper", {"open": True})

    assert result.is_error and flag in result.data["error"]
    assert toolkit.state.latest_record().result == {
        **payload,
        "error": result.data["error"],
    }
    assert "error" not in payload


def test_dashboard_gripper_controls():
    if not shutil.which("node") and not os.environ.get("CI"):
        pytest.skip("Node.js not found on PATH")

    controls = get_repo_root() / "rpent/dashboard/static/primitive_controls.js"
    (vla_grasp_tool,) = (
        _primitives(FakeEnv(), model=FakeModel()).make_vla_grasp_provider().tools()
    )
    schemas = [
        FrankaPrimitives.set_gripper.input_schema,
        vla_grasp_tool.input_schema,
        {"type": "object", "properties": {}},
    ]
    subprocess.run(
        ["node", "--input-type=module", "-", json.dumps(schemas)],
        input=controls.read_text()
        + """
import assert from "node:assert/strict";

const [gripper, grasp, empty] = JSON.parse(process.argv[2]).map(
  input_schema => analyzePrimitiveSchema({input_schema})
);
assert.equal(gripper.expandAdvanced, true);
assert.equal(grasp.expandAdvanced, false);
assert.equal(empty.expandAdvanced, false);
const mode = gripper.fields.find(field => field.name === "mode");
assert.equal(mode.type, "string");
assert.deepEqual(mode.schema.enum, ["open", "close"]);

const values = {open: "false", mode: ""};
const form = {
  querySelectorAll: () => gripper.fields.map(({name}) => ({
    dataset: {field: name},
    classList: {remove() {}},
    querySelectorAll: () => [{value: values[name]}],
  })),
};
assert.deepEqual(readPrimitiveArguments(form, gripper.fields, {}), {open: false});
values.open = "";
values.mode = "close";
assert.deepEqual(readPrimitiveArguments(form, gripper.fields, {}), {mode: "close"});
""",
        text=True,
        check=True,
    )


def test_gripper_tool_registration_and_state_capture(gripper_toolkit, tmp_path):
    toolkit, env = gripper_toolkit
    with closing(CodePolicyTools(toolkit, output_dir=tmp_path)) as provider:
        dashboard = get_robot_spec().resolve_dashboard(argparse.Namespace())
        for names in (
            {t.name for t in toolkit.list_tools()},
            {t.name for t in provider.robot_tools()},
            dashboard["primitives"],
        ):
            assert "set_gripper" in names
            assert {"open_gripper", "close_gripper"}.isdisjoint(names)

        initial = toolkit.state.latest_step
        result = toolkit.execute_tool("set_gripper", {"open": False})
        assert not result.is_error
        assert env.grippers == [False]
        assert toolkit.state.latest_step == initial + 1
        record = toolkit.state.latest_record()
        assert record.command["action"] == "set_gripper"
        assert record.result == {"ok": True, "open": False}
        assert "wrist.png" in record.artifacts
        assert not toolkit.execute_tool("set_gripper", {"mode": "open"}).is_error
        assert not toolkit.execute_tool(
            "set_gripper", {"open": False, "mode": "close"}
        ).is_error
        assert env.grippers == [False, True, False]
