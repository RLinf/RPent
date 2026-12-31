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

"""Offline dual-Franka primitive and state-capture tests."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from robots.dual_franka import dual_franka_manual_call as manual
from robots.dual_franka import get_robot_spec, perception
from robots.dual_franka.perception import (
    back_project,
    load_calibration_bundle,
    segment,
)
from robots.dual_franka.toolkit import DualFrankaToolkit
from robots.dual_franka.tools import (
    DualFrankaPrimitives,
    coerce_arm,
    dump_state,
    view_env_state,
)
from robots.franka.runtime_config import set_robot_config_path
from robots.franka.tools import view_camera_meta
from rpent.dashboard.events import NullDashboardEventSink, StepRecordEvent
from rpent.dashboard.state import DashboardState
from rpent.memory import MemoryManager
from rpent.planner.utils.http_mcp_server import mcp_result
from rpent.session import EnvState


class FakeEnv:
    def __init__(self) -> None:
        self.meta = {}
        self.resets = 0
        self.moves: list[tuple[str, np.ndarray]] = []
        self.rotations: list[tuple[str, np.ndarray]] = []
        self.grippers: list[tuple[str, bool]] = []
        self.chunks: list[np.ndarray] = []

    def reset(self):
        self.resets += 1
        return {"ok": True}

    def move_delta(self, arm, value):
        self.moves.append((arm, np.asarray(value)))
        return {"ok": True, "arm": arm}

    def rotate_delta(self, arm, value):
        self.rotations.append((arm, np.asarray(value)))
        return {"ok": True, "arm": arm}

    def set_gripper(self, arm, *, open: bool):
        self.grippers.append((arm, open))
        return {"ok": True, "arm": arm, "open": open}

    def recover_joint_posture(self, *, reason="", return_to_start=True):
        return {
            "ok": True,
            "reason": reason,
            "return_to_start": return_to_start,
        }

    def get_observation(self):
        return {
            "main_images": np.zeros((8, 8, 3), dtype=np.uint8),
            "extra_view_images": np.ones((2, 8, 8, 3), dtype=np.uint8),
            "main_depths": np.ones((8, 8), dtype=np.float32),
            "extra_view_depths": np.ones((2, 8, 8), dtype=np.float32) * 2,
            "d455_images": np.ones((8, 8, 3), dtype=np.uint8) * 3,
            "d455_depths": np.ones((8, 8), dtype=np.float32) * 4,
            "raw_camera_frames": {
                "base_0_rgb": np.full((10, 12, 3), 7, dtype=np.uint8),
            },
            "raw_camera_depths": {
                "base_0_rgb": np.full((10, 12), 9, dtype=np.float32),
            },
            "states": np.zeros(20, dtype=np.float32),
        }

    def get_robot_state(self):
        return {
            "left_arm": {
                "tcp_pose": [0.5, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0],
                "gripper_open": True,
            },
            "right_arm": {
                "tcp_pose": [0.5, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0],
                "gripper_open": True,
            },
        }

    def get_camera_meta(self):
        return {
            "cameras": {"left_wrist_0_rgb": {"serial": "left", "type": "zed"}},
            "observation_camera_map": {
                "main": "left_wrist_0_rgb",
                "extra_0": "base_0_rgb",
                "extra_1": "right_wrist_0_rgb",
            },
            "agent_observation": {
                "inline_cameras": ["d455"],
                "auxiliary_cameras": ["left_wrist", "base", "right_wrist"],
            },
            "projection_views": {
                "base": {"raw_key": "base_0_rgb", "calibration_key": "base_camera"},
                "d455": {"raw_key": "d455_rgb", "calibration_key": "d455_camera"},
            },
        }

    def chunk_step(self, actions):
        self.chunks.append(np.asarray(actions))
        return {"terminated": False, "truncated": False}


@pytest.mark.parametrize("outcome", ["success", "reset_failure", "capture_failure"])
def test_manual_startup_reset_before_action(
    monkeypatch, tmp_path, dual_franka_robot_config, outcome
):
    env = FakeEnv()
    for component in ("ENV", "VLA", "SAM3"):
        monkeypatch.setenv(f"RPENT_{component}_ENDPOINT", "http://unused.invalid:9999")

    def start_runtime(args, output, events, components, **kwargs):
        assert args.env_endpoint is args.am_endpoint is args.sam3_endpoint is None
        assert components == {"env"}
        assert kwargs["task_description"] == ""
        return [], {"env": env}

    monkeypatch.setattr(
        "robots.dual_franka.robot_spec._init_runtime",
        start_runtime,
    )
    monkeypatch.setattr(
        DualFrankaToolkit, "_ask_operator", lambda *args, **kwargs: "done"
    )
    if outcome == "reset_failure":
        monkeypatch.setattr(env, "reset", lambda: {"ok": False})
    if outcome == "capture_failure":
        observe = env.get_observation

        def fail_observation():
            if env.resets:
                raise RuntimeError("observation unavailable")
            return observe()

        monkeypatch.setattr(env, "get_observation", fail_observation)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manual",
            "--robot-config",
            str(dual_franka_robot_config),
            "--output-dir",
            str(tmp_path / "manual"),
            "--primitive",
            "move_delta",
            "--params",
            '{"arm":"left","delta_xyz":[0.01,0,0]}',
        ],
    )
    if outcome == "success":
        assert manual.main() == 0
        assert env.resets == len(env.moves) == 1
    else:
        with pytest.raises(RuntimeError, match="Manual startup reset not completed"):
            manual.main()
        assert not env.moves


@pytest.mark.parametrize(
    "primitive,params",
    [
        ("move_dleta", {}),
        ("move_delta", {"arm": "invalid", "delta_xyz": [0.01, 0, 0]}),
        ("move_delta", {"arm": "left", "delta_xyz": [0.01]}),
        ("reset", {"unexpected": True}),
    ],
)
def test_invalid_manual_call_never_starts_runtime(
    monkeypatch, tmp_path, primitive, params
):
    def forbidden_runtime(*args, **kwargs):
        pytest.fail("invalid input must not initialize services")

    monkeypatch.setattr(
        "robots.dual_franka.robot_spec._init_runtime", forbidden_runtime
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manual",
            "--output-dir",
            str(tmp_path),
            "--primitive",
            primitive,
            "--params",
            json.dumps(params),
        ],
    )
    with pytest.raises(ValueError):
        manual.main()


class FakeModel:
    def __init__(self, expected_prompt="hand over the cube") -> None:
        self.expected_prompt = expected_prompt

    def predict(self, observation):
        assert observation["task_descriptions"] == self.expected_prompt
        return np.zeros((2, 20), dtype=np.float32)


class FakeSam3Client:
    def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
        assert text_prompt == "white cardboard box interior"
        assert point is None
        mask = np.zeros((8, 8), dtype=bool)
        mask[3:6, 3:6] = True
        return type(
            "FakeSam3Result",
            (),
            {
                "found": True,
                "score": 0.91,
                "box": [3.0, 3.0, 5.0, 5.0],
                "mask": mask,
                "mask_shape": mask.shape,
                "reason": None,
            },
        )()


class BoundaryEnv(FakeEnv):
    def __init__(self) -> None:
        super().__init__()
        self._right_open = True
        self._right_z = 0.5

    def get_robot_state(self):
        return {
            "left_arm": {
                "tcp_pose": [0.5, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0],
                "gripper_open": True,
            },
            "right_arm": {
                "tcp_pose": [0.5, 0.2, self._right_z, 0.0, 0.0, 0.0, 1.0],
                "gripper_open": self._right_open,
            },
        }

    def chunk_step(self, actions):
        self.chunks.append(np.asarray(actions))
        self._right_open = False
        self._right_z += 0.08
        return {"terminated": False, "truncated": False}


def _primitives(env: FakeEnv, *, model=None, check_cancelled=lambda: None):
    return DualFrankaPrimitives(
        env=env,
        model=model,
        task_description="default task",
        vla_instruction="test policy instruction",
        check_cancelled=check_cancelled,
    )


def _tool_names(toolkit: DualFrankaToolkit) -> set[str]:
    return set(toolkit._tools)


def test_scene_reset_is_required_in_both_modes(
    tmp_path: Path, dual_franka_robot_config: Path
):
    set_robot_config_path(dual_franka_robot_config)
    base_kwargs = {
        "env": FakeEnv(),
        "model": None,
        "task_description": "default task",
    }
    evaluation = DualFrankaToolkit(
        runtime_kwargs=dict(base_kwargs),
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "eval-memory"),
        mode="evaluation",
        state_output_dir=tmp_path / "eval-state",
    )
    exploration = DualFrankaToolkit(
        runtime_kwargs=dict(base_kwargs),
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(
            tmp_path / "explore-memory",
            memory_access="inbox_write",
            inbox_cell_tag="dual_franka_t4",
        ),
        mode="exploration",
        attempts_per_session=2,
        state_output_dir=tmp_path / "explore-state",
    )

    assert evaluation.state.load("recording_fingerprint.json", step=None)[
        "robot_config"
    ]
    assert "request_scene_reset" in _tool_names(evaluation)
    assert base_kwargs["env"].resets == 0
    assert evaluation.execute_tool(
        "move_delta", {"arm": "right", "delta_xyz": [0, 0, 0.01]}
    ).is_error
    assert "request_operator_verdict" in _tool_names(evaluation)
    refused_eval = evaluation.execute_tool(
        "finish", {"status": "success", "summary": "not confirmed"}
    )
    assert refused_eval.data["error"] == "finish refused"
    assert refused_eval.data.get("_finish", False) is False
    evaluation._read_operator_line = lambda prompt: "done"
    assert not evaluation.execute_tool(
        "request_scene_reset", {"reason": "prepare"}
    ).is_error
    assert base_kwargs["env"].resets == 1
    assert not evaluation.execute_tool(
        "move_delta", {"arm": "right", "delta_xyz": [0, 0, 0.01]}
    ).is_error
    evaluation._read_operator_line = lambda prompt: "success checked by operator"
    evaluation.execute_tool("request_operator_verdict", {})
    accepted_eval = evaluation.execute_tool(
        "finish", {"status": "success", "summary": "confirmed"}
    )
    assert accepted_eval.data.get("_finish", False) is True
    assert evaluation.solved()
    assert "request_scene_reset" in _tool_names(exploration)
    assert "request_operator_verdict" in _tool_names(exploration)

    refused = exploration.execute_tool(
        "finish",
        {"status": "success", "summary": "agent thinks done"},
    )
    assert refused.data["error"].startswith("finish refused")
    assert refused.data.get("_finish", False) is False

    exploration._read_operator_line = lambda prompt: "done"
    exploration.execute_tool("request_scene_reset", {"reason": "prepare"})
    exploration._read_operator_line = lambda prompt: "success"
    exploration.execute_tool("request_operator_verdict", {})
    accepted = exploration.execute_tool(
        "finish",
        {"status": "success", "summary": "operator accepted"},
    )
    assert accepted.data.get("_finish", False) is True
    assert accepted.data["operator_verdict"] == "success"


@pytest.mark.parametrize("previous", ["success", "failure"])
def test_evaluation_continue_clears_previous_verdict(
    tmp_path: Path, dual_franka_robot_config: Path, previous: str
) -> None:
    """A revised verdict keeps the attempt open until the operator judges it again."""
    set_robot_config_path(dual_franka_robot_config)
    replies = iter(["done", previous, "continue check again", "success confirmed"])
    toolkit = DualFrankaToolkit(
        runtime_kwargs={"env": FakeEnv(), "model": None, "task_description": "test"},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
        operator_input=lambda prompt, cancelled: next(replies),
    )
    try:
        reset = toolkit.execute_tool("request_scene_reset", {"reason": "start"})
        assert not reset.is_error
        first = toolkit.execute_tool("request_operator_verdict", {})
        assert first.data["status"] == previous

        revised = toolkit.execute_tool("request_operator_verdict", {}).data
        assert revised["status"] == "continue"
        assert revised["operator_notes"] == "check again"
        assert not toolkit.solved()
        finish = {"status": "success", "summary": "done"}
        assert toolkit.execute_tool("finish", finish).is_error

        final = toolkit.execute_tool("request_operator_verdict", {})
        assert final.data["status"] == "success"
        assert toolkit.execute_tool("finish", finish).data["_finish"]
        assert toolkit.solved()
    finally:
        toolkit.close()


def test_scene_reset_waits_for_operator_then_resets_robot(
    tmp_path: Path, dual_franka_robot_config: Path
):
    set_robot_config_path(dual_franka_robot_config)
    env = FakeEnv()
    exploration = DualFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "model": None,
            "task_description": "default task",
        },
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(
            tmp_path / "explore-memory",
            memory_access="inbox_write",
            inbox_cell_tag="dual_franka_t4",
        ),
        mode="exploration",
        attempts_per_session=2,
        state_output_dir=tmp_path / "explore-state",
    )
    exploration._read_operator_line = lambda prompt: "done"

    result = exploration.execute_tool(
        "request_scene_reset",
        {
            "reason": "retry with restored layout",
            "expected_scene_state": "objects back at the starting positions",
        },
    ).data

    assert env.resets == 1
    assert result["result"]["robot_reset"] == {"ok": True}
    assert exploration._attempt_budget.attempt == 1
    assert result["result"]["scene_reset_confirmed"] is True
    assert "robot posture reset" in result["result"]["notice"]


def test_arm_and_vec3_validation_and_motion_forwarding():
    env = FakeEnv()
    primitives = _primitives(env)

    primitives.move_delta("left", [0.01, 0.0, -0.02])
    primitives.rotate_delta("right", [0.0, 0.0, 0.1])
    primitives.open_gripper("left")
    primitives.close_gripper("right")

    assert env.moves[0][0] == "left"
    np.testing.assert_allclose(env.moves[0][1], [0.01, 0.0, -0.02])
    assert env.rotations[0][0] == "right"
    assert env.grippers == [("left", True), ("right", False)]

    assert coerce_arm("LEFT") == "left"
    with pytest.raises(ValueError, match="left.*right"):
        coerce_arm("both")


def test_dump_state_saves_three_camera_artifacts(tmp_path: Path):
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
        "left_wrist.png",
        "left_wrist_depth.npy",
        "base.png",
        "base_depth.npy",
        "right_wrist.png",
        "right_wrist_depth.npy",
        "d455.png",
        "d455_depth.npy",
        "camera_meta.json",
    }
    output_native = view_env_state(state=state)
    output = output_native.data
    assert output_native.images == [state.load_bytes("d455.png")]
    assert output["artifact_images"] == ["base", "d455", "left_wrist", "right_wrist"]
    assert output["image_block_order"] == ["d455"]
    np.testing.assert_array_equal(state.load("base.png"), 7)
    np.testing.assert_array_equal(state.load("base_depth.npy"), 9)
    camera_meta = view_camera_meta(state=state).data["camera_meta"]
    assert camera_meta["observation_camera_map"]["main"] == "left_wrist_0_rgb"


def test_dashboard_discovers_dual_franka_camera_artifacts(tmp_path: Path):
    state = EnvState(tmp_path / "state")
    record = dump_state(
        _primitives(FakeEnv()), state, command=None, result=None, elapsed_s=None
    )
    dashboard = DashboardState(
        output_dir=tmp_path,
        dashboard_spec=get_robot_spec().resolve_dashboard(argparse.Namespace()),
    )
    dashboard.emit(StepRecordEvent(record, state))

    for camera in ("base", "d455", "left_wrist", "right_wrist"):
        assert dashboard.frame(camera) == state.load_bytes(f"{camera}.png")
    assert dashboard.frame("d455_depth") is None


def test_view_env_state_emits_multimodal_image_blocks(tmp_path: Path):
    env = FakeEnv()
    primitives = _primitives(env)
    state = EnvState(tmp_path)

    dump_state(primitives, state, command=None, result=None, elapsed_s=None)
    output_native = view_env_state(state=state)
    output = output_native.data
    # Routine planner snapshots inline only D455, while auxiliary camera
    # artifacts stay available through returned paths/read_image.
    assert output["images"] == ["d455"]
    assert output["image_block_order"] == output["images"]
    assert output["artifact_images"] == ["base", "d455", "left_wrist", "right_wrist"]

    blocks = mcp_result(output_native)["content"]
    image_blocks = [b for b in blocks if b.get("type") == "image"]
    assert len(image_blocks) == 1
    text_block = next(b for b in blocks if b.get("type") == "text")
    # Image bytes must be lifted out of the text block, not serialized into it.
    assert "_image_" not in text_block["text"]


def test_nonpositive_and_nonfinite_depth_are_excluded_from_projection_and_mask(
    tmp_path, dual_franka_robot_config
):
    set_robot_config_path(dual_franka_robot_config)
    state = EnvState(tmp_path / "state")
    depth = np.full((8, 8), 0.5, dtype=np.float32)
    depth[3:6, 3:6] = [
        [np.nan, np.inf, 0.0],
        [-1.0, 0.75, 0.25],
        [0.5, 0.625, 0.375],
    ]
    intrinsics = {"fx": 100, "fy": 100, "ppx": 4, "ppy": 4}
    with state.record_step(state=FakeEnv().get_robot_state()) as step:
        state.save("d455_depth.npy", depth, step=step)
        state.save("d455.png", np.zeros((8, 8, 3), dtype=np.uint8), step=step)
        state.save(
            "camera_meta.json",
            {"d455_rgb": {"color_intrinsics": intrinsics}},
            step=step,
        )

    result = back_project(row=4, col=4, window_radius=1, state=state).data
    assert result["depth_m"] == 0.5
    assert result["valid_depth_pixels_in_window"] == 5
    report = json.loads(Path(result["diagnostic_artifacts"]["report_json"]).read_text())
    assert report["depth_patch"]["valid_pixels"] == 5
    assert report["depth_patch"]["median_m"] == 0.5
    with pytest.raises(perception.InvalidDepthError, match="no valid depth"):
        back_project(row=3, col=3, window_radius=0, state=state)

    mask = segment(
        prompt="white cardboard box interior",
        min_valid_depth_pixels=6,
        state=state,
        sam3_client=FakeSam3Client(),
    ).data
    assert mask["mask_pixels"] == 9
    assert mask["valid_depth_pixels"] == 5
    assert mask["world_error"] == "too few valid d455 depth pixels (5)"
    assert mask["point_xyz"] is None


@pytest.mark.parametrize("intrinsics_key", ["raw_color_intrinsics", "color_intrinsics"])
def test_back_project_reads_rpent_state_artifacts(tmp_path: Path, intrinsics_key: str):
    state = EnvState(tmp_path)
    with state.record_step(
        state={
            "raw": {
                "left": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]},
                "right": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]},
            }
        }
    ) as step:
        state.save("base_depth.npy", np.full((4, 4), 0.5), step=step)
        state.save(
            "camera_meta.json",
            {
                "base_0_rgb": {
                    intrinsics_key: {
                        "fx": 100,
                        "fy": 100,
                        "ppx": 2,
                        "ppy": 2,
                    }
                }
            },
            step=step,
        )

    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        f"    base_camera: {fixtures / 'third_to_right_base_calib_eye_on_base.yaml'}\n"
        "  projection_views:\n"
        "    base:\n"
        "      raw_key: base_0_rgb\n"
        "      calibration_key: base_camera\n"
        "      display_name: base RealSense\n"
        "  base_frames:\n"
        "    T_right_base_left_base:\n"
        "      matrix:\n"
        "        - [1.0, 0.0, 0.0, 0.0]\n"
        "        - [0.0, 1.0, 0.0, 0.69]\n"
        "        - [0.0, 0.0, 1.0, 0.0]\n"
        "        - [0.0, 0.0, 0.0, 1.0]\n"
    )
    set_robot_config_path(config)
    try:
        result_native = back_project(camera="base", row=2, col=2, state=state)
        result = result_native.data
    finally:
        set_robot_config_path(None)

    assert result["coordinate_frame"] == "right_base"
    assert result["depth_m"] == 0.5
    assert len(result["point_xyz"]) == 3


def test_load_calibration_bundle_merges_easy_handeye_yamls_and_robot_config(
    tmp_path: Path,
):
    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        f"    base_camera: {fixtures / 'third_to_right_base_calib_eye_on_base.yaml'}\n"
        f"    d455_camera: {fixtures / 'd455_to_right_base_eye_on_base.yaml'}\n"
        "  localization_validity:\n"
        "    base_camera:\n"
        "      depth_m: [0.2, 0.9]\n"
        "  base_frames:\n"
        "    T_right_base_left_base:\n"
        "      matrix:\n"
        "        - [1.0, 0.0, 0.0, 0.02]\n"
        "        - [0.0, 1.0, 0.0, 0.7]\n"
        "        - [0.0, 0.0, 1.0, 0.0]\n"
        "        - [0.0, 0.0, 0.0, 1.0]\n"
    )
    set_robot_config_path(config)
    try:
        bundle = load_calibration_bundle()
    finally:
        set_robot_config_path(None)

    # easy_handeye YAML entries load verbatim, keyed by camera role.
    assert bundle["base_camera"]["source_name"] == (
        "third_to_right_base_calib_eye_on_base.yaml"
    )
    assert bundle["base_camera"]["parameters"]["robot_base_frame"] == "right_base"
    assert bundle["base_camera"]["transformation"]["qw"] == pytest.approx(
        0.39683199797658536
    )
    assert bundle["d455_camera"]["transformation"]["x"] == pytest.approx(
        1.0742812281624636
    )
    # Robot-config sections merge on top of the YAML entries.
    assert bundle["base_camera"]["localization_validity"] == {"depth_m": [0.2, 0.9]}
    assert bundle["base_frames"]["T_right_base_left_base"]["matrix"][0][3] == 0.02


def test_load_calibration_bundle_rejects_missing_easy_handeye_yaml(tmp_path: Path):
    config = tmp_path / "robot_config.yaml"
    config.write_text(
        "perception:\n  calibration:\n    base_camera: /nonexistent/base_camera.yaml\n"
    )
    set_robot_config_path(config)
    try:
        with pytest.raises(ValueError, match="base_camera"):
            load_calibration_bundle()
    finally:
        set_robot_config_path(None)


@pytest.mark.parametrize("parallel", [False, True])
def test_back_project_returns_annotated_image_block(
    tmp_path: Path, monkeypatch, parallel
):
    state = EnvState(tmp_path)
    with state.record_step(
        state={
            "raw": {
                "left": {"tcp_pose": np.array([0, 0, 0, 0, 0, 0, 1])},
                "right": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]},
            }
        }
    ) as step:
        state.save("d455.png", np.zeros((8, 8, 3), dtype=np.uint8), step=step)
        state.save("d455_depth.npy", np.full((8, 8), 0.5), step=step)
        state.save(
            "camera_meta.json",
            {
                "d455_rgb": {
                    "color_intrinsics": {
                        "fx": 100,
                        "fy": 100,
                        "ppx": 4,
                        "ppy": 4,
                    }
                }
            },
            step=step,
        )

    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        f"    d455_camera: {fixtures / 'd455_to_right_base_eye_on_base.yaml'}\n"
        "  projection_views:\n"
        "    d455:\n"
        "      raw_key: d455_rgb\n"
        "      calibration_key: d455_camera\n"
        "      display_name: D455\n"
        "  base_frames:\n"
        "    T_right_base_left_base:\n"
        "      matrix:\n"
        "        - [1.0, 0.0, 0.0, 0.01]\n"
        "        - [0.0, 1.0, 0.0, 0.69]\n"
        "        - [0.0, 0.0, 1.0, 0.0]\n"
        "        - [0.0, 0.0, 0.0, 1.0]\n"
    )
    targets = ["first", "second"] if parallel else ["first"]
    save = state.save
    save_barrier = threading.Barrier(len(targets))

    def synchronized_save(name, value, **kwargs):
        if name.startswith("d455_back_project_") and name.endswith("_annotated.png"):
            # Both calls have allocated names before either writes its report.
            save_barrier.wait(timeout=3)
        return save(name, value, **kwargs)

    monkeypatch.setattr(state, "save", synchronized_save)
    set_robot_config_path(config)
    try:
        call = partial(back_project, row=4, col=4, state=state)
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            results = list(pool.map(lambda target: call(target_name=target), targets))
        result_native = results[0]
        result = result_native.data

        failed_names = []
        saved_images = []

        def fail_json_save(name, value, **kwargs):
            if name.startswith("d455_back_project_"):
                if name.endswith(".json"):
                    failed_names.append(name)
                    return None
                saved_images.append(name)
            return save(name, value, **kwargs)

        monkeypatch.setattr(state, "save", fail_json_save)
        failed = call(target_name="failed")
        assert "failed to save back-project report" in failed.data["diagnostic_error"]
        failed_image = state.load_bytes(saved_images[0])
        monkeypatch.setattr(state, "save", save)
        following = call(target_name="following")
        following_paths = following.data["diagnostic_artifacts"]
        assert following_paths["report_json"] not in {
            str(state.artifact_path(name)) for name in failed_names
        }
        assert following_paths["annotated_image"] not in {
            str(state.artifact_path(name)) for name in saved_images
        }
        assert state.load_bytes(saved_images[0]) == failed_image
    finally:
        set_robot_config_path(None)

    for key in ("report_json", "annotated_image"):
        assert len({item.data["diagnostic_artifacts"][key] for item in results}) == len(
            targets
        )
    for target, item in zip(targets, results, strict=True):
        paths = item.data["diagnostic_artifacts"]
        report = json.loads(Path(paths["report_json"]).read_text())
        assert report["projection"]["target_name"] == target
        assert report["annotated_image"] == paths["annotated_image"]
        assert item.images == [Path(paths["annotated_image"]).read_bytes()]

    assert result["coordinate_frame"] == "right_base"
    assert result["tcp_delta_coordinate_frame"] == "right_base"
    assert result["left_tcp_xyz"] == [0.01, 0.69, 0.0]
    assert result["right_tcp_xyz"] == [0.0, 0.0, 0.0]
    point = np.asarray(result["point_xyz"])
    np.testing.assert_allclose(
        result["delta_left_tcp_to_point_xyz"],
        point - np.asarray(result["left_tcp_xyz"]),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        result["delta_right_tcp_to_point_xyz"],
        point - np.asarray(result["right_tcp_xyz"]),
        atol=1e-5,
    )
    assert result["diagnostic_artifacts"]["annotated_image"].endswith(".png")
    assert result_native.images and all(result_native.images)
    assert result["image_block_order"] == ["d455_selection_diagnostic"]

    blocks = mcp_result(result_native)["content"]
    image_blocks = [b for b in blocks if b.get("type") == "image"]
    assert len(image_blocks) == 1
    text_block = next(b for b in blocks if b.get("type") == "text")
    assert "_image_" not in text_block["text"]


@pytest.mark.parametrize("parallel", [False, True])
def test_segment_returns_mask_overlay_and_world_point(tmp_path, monkeypatch, parallel):
    state = EnvState(tmp_path)
    with state.record_step(
        state={
            "raw": {
                "left": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]},
                "right": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]},
            }
        }
    ) as step:
        state.save("d455.png", np.zeros((8, 8, 3), dtype=np.uint8), step=step)
        state.save("d455_depth.npy", np.full((8, 8), 0.5), step=step)
        state.save(
            "camera_meta.json",
            {
                "d455_rgb": {
                    "color_intrinsics": {
                        "fx": 100,
                        "fy": 100,
                        "ppx": 4,
                        "ppy": 4,
                    }
                }
            },
            step=step,
        )

    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "perception:\n"
        "  calibration:\n"
        f"    d455_camera: {fixtures / 'd455_to_right_base_eye_on_base.yaml'}\n"
        "  projection_views:\n"
        "    d455:\n"
        "      raw_key: d455_rgb\n"
        "      calibration_key: d455_camera\n"
        "      display_name: D455\n"
        "  base_frames:\n"
        "    T_right_base_left_base:\n"
        "      matrix:\n"
        "        - [1.0, 0.0, 0.0, 0.01]\n"
        "        - [0.0, 1.0, 0.0, 0.69]\n"
        "        - [0.0, 0.0, 1.0, 0.0]\n"
        "        - [0.0, 0.0, 0.0, 1.0]\n"
    )
    targets = ["first", "second"] if parallel else ["first"]
    barrier = threading.Barrier(len(targets))
    localize = perception._mask_to_camera_world

    def synchronized_localize(*args, **kwargs):
        # Both calls reach localization before either can save an artifact.
        barrier.wait(timeout=3)
        return localize(*args, **kwargs)

    monkeypatch.setattr(perception, "_mask_to_camera_world", synchronized_localize)
    save = state.save
    save_barrier = threading.Barrier(len(targets))

    def synchronized_save(name, value, **kwargs):
        if name.startswith("d455_segment_overlay_"):
            save_barrier.wait(timeout=3)
        return save(name, value, **kwargs)

    monkeypatch.setattr(state, "save", synchronized_save)
    set_robot_config_path(config)
    try:
        call = partial(
            segment,
            prompt="white cardboard box interior",
            min_valid_depth_pixels=1,
            state=state,
            sam3_client=FakeSam3Client(),
        )
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            results = list(pool.map(lambda target: call(target_name=target), targets))
        result_native = results[0]
        result = result_native.data

        monkeypatch.setattr(perception, "_mask_to_camera_world", localize)
        failed_names = []

        def fail_json_save(name, value, **kwargs):
            if name.startswith("d455_segment_") and name.endswith(".json"):
                failed_names.append(name)
                return None
            return save(name, value, **kwargs)

        monkeypatch.setattr(state, "save", fail_json_save)
        failed = call(target_name="failed")
        failed_overlay = state.load_bytes(failed.data["overlay_artifact"])
        monkeypatch.setattr(state, "save", save)
        following = call(target_name="following")
        assert failed.is_error
        assert not following.is_error
        assert following.data["segment_artifact"] not in failed_names
        assert following.data["overlay_artifact"] != failed.data["overlay_artifact"]
        assert state.load_bytes(failed.data["overlay_artifact"]) == failed_overlay
        assert (
            state.load(following.data["segment_artifact"])["target_name"] == "following"
        )
    finally:
        set_robot_config_path(None)

    assert len({item.data["segment_artifact"] for item in results}) == len(targets)
    assert len({item.data["overlay_artifact"] for item in results}) == len(targets)
    for target, item in zip(targets, results, strict=True):
        assert not item.is_error
        assert state.load(item.data["segment_artifact"])["target_name"] == target
        assert item.images == [state.load_bytes(item.data["overlay_artifact"])]
    assert result["ok"]
    assert result["found"]
    assert result["coordinate_frame"] == "right_base"
    assert result["tcp_delta_coordinate_frame"] == "right_base"
    assert "delta_left_tcp_to_point_xyz" in result
    assert "delta_right_tcp_to_point_xyz" in result
    assert len(result["point_xyz"]) == 3
    assert result["centroid_pixel"] == [4, 4]
    assert result["segment_artifact"].startswith("d455_segment_")
    assert result["overlay_artifact"].startswith("d455_segment_overlay_")
    assert result_native.images and all(result_native.images)
    assert result["image_block_order"] == ["d455_segment_overlay"]

    blocks = mcp_result(result_native)["content"]
    image_blocks = [b for b in blocks if b.get("type") == "image"]
    assert len(image_blocks) == 1


def test_segment_without_sam3_client_falls_back(tmp_path: Path):
    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass

    result_native = segment(prompt="cup", state=state, sam3_client=None)
    result = result_native.data

    assert not result["ok"]
    assert "SAM3 client is not configured" in result["error"]
    assert "back_project" in result["fallback"]


def _vla_tool(primitives, name):
    from rpent.tools.robot.action_model import ActionModelProvider

    return ActionModelProvider(
        "dual_franka.vla",
        getattr(primitives, name),
        model=primitives.model,
        preserve_result=False,
    ).tools()[0]


def test_vla_grasp_runs_bounded_chunks():
    env = FakeEnv()
    primitives = _primitives(env, model=FakeModel())

    result_native = _vla_tool(primitives, "vla_grasp")(
        prompt="hand over the cube", max_chunks=3
    )
    result = result_native.data

    assert result["chunks_executed"] == 3
    assert len(env.chunks) == 3


def test_recover_joint_posture_forwards_to_env():
    env = FakeEnv()
    primitives = _primitives(env)

    result_native = primitives.recover_joint_posture(reason="joint drift")
    result = result_native.data

    assert result["ok"]
    assert result["reason"] == "joint drift"


def test_named_vla_uses_configured_instruction_and_semantic_boundary():
    instruction = "custom checkpoint instruction"
    env = BoundaryEnv()
    primitives = DualFrankaPrimitives(
        env=env,
        model=FakeModel(expected_prompt=instruction),
        task_description="planner task description",
        vla_instruction=instruction,
        check_cancelled=lambda: None,
    )

    result_native = _vla_tool(primitives, "vla_right_grasp")(
        prompt="grasp the next task-allowed object", max_chunks=2
    )
    result = result_native.data

    assert result["ok"]
    assert result["skill_name"] == "vla_right_grasp"
    assert result["prompt_overridden"]
    assert result["effective_policy_prompt"] == instruction
    assert result["boundary"] == "grasp"
    assert result["boundary_reached"]
    assert len(env.chunks) == 3


def test_dual_franka_vla_validation():
    env = BoundaryEnv()

    class BadModel:
        def __init__(self, out):
            self.out = out

        def predict(self, obs):
            return self.out

    prim_bad_shape = _primitives(
        env, model=BadModel(np.zeros((2, 14), dtype=np.float32))
    )
    with pytest.raises(RuntimeError, match=r"\[chunk, 20\]"):
        _vla_tool(prim_bad_shape, "vla_right_grasp")(prompt="grasp", max_chunks=1)

    bad = np.zeros((2, 20), dtype=np.float32)
    bad[0, 3] = np.nan
    prim_nan = _primitives(env, model=BadModel(bad))
    with pytest.raises(RuntimeError, match="non-finite"):
        _vla_tool(prim_nan, "vla_right_grasp")(prompt="grasp", max_chunks=1)

    with pytest.raises(ValueError, match="prompt must be non-empty"):
        _vla_tool(prim_nan, "vla_right_grasp")(prompt="   ", max_chunks=1)
    with pytest.raises(ValueError, match="unknown VLA skill boundary"):
        prim_nan._vla_skill_hooks(
            skill_name="vla_bad", boundary="invalid", prompt="grasp"
        )


def test_named_vla_handoff_and_place_boundaries(monkeypatch):
    from robots.dual_franka import tools as df_tools

    clock = {"now": 100.0}
    monkeypatch.setattr(df_tools.time, "monotonic", lambda: clock["now"])

    class HandoffEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self._right_open = False

        def get_robot_state(self):
            return {
                "left_arm": {
                    "tcp_pose": [0.5, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0],
                    "gripper_open": False,
                },
                "right_arm": {
                    "tcp_pose": [0.5, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0],
                    "gripper_open": self._right_open,
                },
            }

        def chunk_step(self, actions):
            self.chunks.append(np.asarray(actions))
            if not self._right_open:
                self._right_open = True
            else:
                clock["now"] += 0.8
            return {"terminated": False, "truncated": False}

    class PlaceEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self._left_open = False
            self._left_z = 0.4

        def get_robot_state(self):
            return {
                "left_arm": {
                    "tcp_pose": [0.5, -0.2, self._left_z, 0.0, 0.0, 0.0, 1.0],
                    "gripper_open": self._left_open,
                },
                "right_arm": {
                    "tcp_pose": [0.5, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0],
                    "gripper_open": True,
                },
            }

        def chunk_step(self, actions):
            self.chunks.append(np.asarray(actions))
            self._left_open = True
            self._left_z += 0.06
            return {"terminated": False, "truncated": False}

    handoff_env = HandoffEnv()
    handoff_prim = _primitives(
        handoff_env, model=FakeModel(expected_prompt="test policy instruction")
    )
    handoff_res = _vla_tool(handoff_prim, "vla_handoff")(
        prompt="transfer cube", max_chunks=2
    ).data
    assert handoff_res["ok"]
    assert handoff_res["boundary"] == "handoff"
    assert handoff_res["boundary_reached"]
    assert handoff_res["stop_rule"]["condition"] == "right_gripper_opened_then_delay"
    assert handoff_res["stop_rule"]["right_open_step"] == 1
    assert handoff_res["stop_rule"]["elapsed_after_open_s"] >= 1.5
    assert handoff_res["steps_executed"] == 3
    assert handoff_res["chunks_executed"] == 2
    assert handoff_res["prompt_overridden"] is True
    assert handoff_res["action_summary"]["count"] == 4
    assert handoff_res["action_summary"]["first_policy_state_shape"] == [20]

    place_env = PlaceEnv()
    place_prim = _primitives(
        place_env, model=FakeModel(expected_prompt="test policy instruction")
    )
    place_res = _vla_tool(place_prim, "vla_left_place")(
        prompt="place cube", max_chunks=2
    ).data
    assert place_res["ok"]
    assert place_res["boundary"] == "place"
    assert place_res["boundary_reached"]
    assert place_res["stop_rule"]["condition"] == "left_gripper_opened_then_lifted"
    assert place_res["stop_rule"]["left_open_step"] == 1
    assert place_res["stop_rule"]["lift_m"] == pytest.approx(0.12)
    assert place_res["steps_executed"] == 3


def test_named_vla_without_model_raises_and_declared_tools_match_mounted(
    tmp_path: Path, dual_franka_robot_config: Path
):
    set_robot_config_path(dual_franka_robot_config)
    env = BoundaryEnv()
    no_model_prim = _primitives(env, model=None)
    for skill in ("vla_right_grasp", "vla_handoff", "vla_left_place"):
        with pytest.raises(RuntimeError, match=f"{skill} requires --am-endpoint"):
            getattr(no_model_prim, skill)(prompt="do skill")

    toolkit = DualFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "model": FakeModel(expected_prompt="test policy instruction"),
            "task_description": "default task",
            "vla_instruction": "test policy instruction",
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        mode="evaluation",
        state_output_dir=tmp_path / "state",
    )
    try:
        declared = {d.name: d for d in DualFrankaToolkit.declared_tools()}
        for skill in ("vla_right_grasp", "vla_handoff", "vla_left_place"):
            assert declared[skill].requires_action_model is True
            assert declared[skill].name == toolkit._tools[skill].name
            assert declared[skill].description == toolkit._tools[skill].description
            assert declared[skill].input_schema == toolkit._tools[skill].input_schema
            assert toolkit._tools[skill].preserve_result is False
        provider_names = {
            name for p in toolkit.providers for name in toolkit.provider_tool_names(p)
        }
        assert {"vla_right_grasp", "vla_handoff", "vla_left_place"} <= provider_names

        # Refused before scene reset.
        refused = toolkit.execute_tool("vla_right_grasp", {"prompt": "grasp"})
        assert refused.data.get("motion_refused") is True
        assert not env.chunks

        # Succeeds after scene reset, and direct verdict refuses subsequent calls.
        toolkit._read_operator_line = lambda prompt: "done"
        assert not toolkit.execute_tool(
            "request_scene_reset", {"reason": "ok"}
        ).is_error
        ok = toolkit.execute_tool(
            "vla_right_grasp", {"prompt": "grasp it", "max_chunks": 2}
        )
        assert not ok.is_error
        assert "tool_result" not in ok.data
        assert ok.data["result"]["boundary_reached"] is True
        assert len(env.chunks) == 3

        # Stale state must not leak after a failing rollout.
        orig_predict = toolkit._primitives.model.predict
        calls = {"n": 0}

        def fail_once(obs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return orig_predict(obs)

        toolkit._primitives.model.predict = fail_once
        err = toolkit.execute_tool(
            "vla_right_grasp", {"prompt": "retry", "max_chunks": 1}
        )
        assert err.is_error
        env._right_open = True
        env._right_z = 0.5
        env.chunks.clear()
        rerun = toolkit.execute_tool(
            "vla_right_grasp", {"prompt": "second try", "max_chunks": 2}
        )
        assert not rerun.is_error
        assert "tool_result" not in rerun.data
        assert rerun.data["result"]["steps_executed"] == 3
        assert rerun.data["result"]["requested_prompt"] == "second try"

        # Operator abort refuses subsequent VLA motion.
        toolkit._operator_aborted = True
        aborted = toolkit.execute_tool("vla_handoff", {"prompt": "transfer"})
        assert aborted.data.get("motion_refused") is True
    finally:
        toolkit.close()


def test_vla_rejects_invalid_max_chunks_before_env_access(
    tmp_path: Path, dual_franka_robot_config: Path
):
    set_robot_config_path(dual_franka_robot_config)
    env = BoundaryEnv()
    model = FakeModel(expected_prompt="test policy instruction")
    primitives = _primitives(env, model=model)
    for bad in (0, 21, True, 2.5):
        with pytest.raises(ValueError, match="max_chunks"):
            _vla_tool(primitives, "vla_right_grasp")(prompt="grasp it", max_chunks=bad)
    assert not env.chunks

    toolkit = DualFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "model": model,
            "task_description": "default task",
            "vla_instruction": "test policy instruction",
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        mode="evaluation",
        state_output_dir=tmp_path / "state",
    )
    try:
        toolkit._read_operator_line = lambda prompt: "done"
        assert not toolkit.execute_tool(
            "request_scene_reset", {"reason": "ok"}
        ).is_error
        for bad in (0, 21, True, 2.5):
            res = toolkit.execute_tool(
                "vla_right_grasp", {"prompt": "grasp it", "max_chunks": bad}
            )
            assert res.is_error
        assert not env.chunks
    finally:
        toolkit.close()


def test_code_policy_preserves_dual_franka_operator_gates(
    tmp_path, dual_franka_robot_config, monkeypatch
):
    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.utils import logging as logging_module

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    set_robot_config_path(dual_franka_robot_config)
    env = FakeEnv()
    toolkit = DualFrankaToolkit(
        runtime_kwargs={"env": env, "model": None, "task_description": "test"},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        mode="evaluation",
        state_output_dir=tmp_path / "state",
    )
    try:
        provider = CodePolicyTools(toolkit, output_dir=tmp_path)
        try:
            setup = toolkit.execute_tool("describe_dual_franka_setup", {}).data
            assert setup["vla"] is None
            assert "move_delta" in setup["available_primitives"]
            assert "vla_right_grasp" not in setup["available_primitives"]
            code = "robo.move_delta(arm='right', delta_xyz=[0.0, 0.0, 0.01])"
            blocked = provider.execute_tool("python", {"code": code})
            assert blocked.data["last_tool_result"].get("error")
            assert not env.moves
            toolkit._read_operator_line = lambda prompt: "done"
            reset = provider.execute_tool("request_scene_reset", {"reason": "test"})
            assert not reset.is_error
            observed = provider.execute_tool("python", {"code": "robo.observe()"})
            assert observed.data["exception"] is None
            assert observed.images
            assert not env.moves
            moved = provider.execute_tool("python", {"code": code})
            assert moved.data["exception"] is None
            assert not moved.data["last_tool_result"].get("error")
            assert len(env.moves) == 1
            refused = provider.execute_tool(
                "python", {"code": "robo.finish(status='success', summary='test')"}
            )
            assert refused.data["last_tool_result"].get("error")
            assert not refused.data.get("_finish")
            toolkit._read_operator_line = lambda prompt: "success checked by operator"
            verdict = provider.execute_tool("request_operator_verdict", {})
            assert not verdict.is_error
            assert provider.execute_tool(
                "python", {"code": "robo.finish(status='success', summary='confirmed')"}
            ).data["_finish"]
        finally:
            provider.close()
    finally:
        toolkit.close()
