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

from pathlib import Path

import numpy as np
import pytest

from robots.franka.perception import back_project, load_calibration_bundle
from robots.franka.runtime_config import (
    set_robot_config_path,
    validate_calibration_sources,
)
from robots.franka.tools import (
    FrankaPrimitives,
    coerce_vec3,
    dump_state,
    view_camera_meta,
    view_env_state,
)
from rpent.session import EnvState


class FakeEnv:
    def __init__(self) -> None:
        self.moves: list[np.ndarray] = []
        self.rotations: list[np.ndarray] = []
        self.gripper_open = True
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
    def predict(self, observation, options=None):
        assert observation["task_descriptions"] == "pick up the cube"
        assert options == {"mode": "eval"}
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


def test_gripper_error_preserves_environment_payload(monkeypatch):
    env = FakeEnv()
    payload = {"ok": False, "error": "gripper blocked"}
    monkeypatch.setattr(env, "set_gripper", lambda **kwargs: payload)

    result = _primitives(env).close_gripper()

    assert result.is_error
    assert result.to_dict() == {"ok": False, "error": "gripper blocked"}
    assert payload == {"ok": False, "error": "gripper blocked"}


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

    result_native = primitives.vla_grasp("pick up the cube", max_chunks=3)
    result = result_native.data

    assert result["chunks_executed"] == 3
    assert len(env.chunks) == 3
    # Obs is fetched once, then threaded from each chunk_step result.
    assert env.observation_calls == 1


def test_back_project_reads_rpent_state_artifacts(tmp_path: Path):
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


def test_franka_back_project_and_flash_read_pending_async_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import numpy as np
    from PIL import Image

    from robots.franka.flash.common import localize
    from robots.franka.perception import (
        _load_cached_depth,
        _save_selected_pixel_overlay,
    )
    from rpent.session import EnvState

    state = EnvState(tmp_path)
    gate = threading.Event()
    orig_worker = state._artifacts._worker_loop  # noqa: SLF001

    def _blocked_worker():
        gate.wait(timeout=5.0)
        orig_worker()

    monkeypatch.setattr(state._artifacts, "_worker_loop", _blocked_worker)  # noqa: SLF001
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    depth = np.full((16, 16), 0.5, dtype=np.float32)
    diag = None
    diag_again = None
    try:
        with state.record_step(state={"raw_base_state": {}}) as step_idx:
            state.save("wrist.png", rgb, step=step_idx)
            state.save("wrist_depth.npy", depth, step=step_idx)
        loaded_depth, _ = _load_cached_depth(
            state=state, step_idx=0, camera_key="main", depth_cache=None
        )
        assert loaded_depth.shape == (16, 16)
        assert np.allclose(loaded_depth, 0.5)
        diag = _save_selected_pixel_overlay(
            state=state,
            step_idx=0,
            meta={"cameras": {"main": {"camera_name": "main"}}},
            camera_alias="main",
            row=4,
            col=4,
            projection={"point_base": [0.1, 0.2, 0.3]},
        )
        diag_again = _save_selected_pixel_overlay(
            state=state,
            step_idx=0,
            meta={"cameras": {"main": {"camera_name": "main"}}},
            camera_alias="main",
            row=4,
            col=4,
            projection={"point_base": [0.1, 0.2, 0.3]},
        )
        assert diag is not None
        assert diag_again is not None
        assert diag == diag_again
        # Verify raw pending bytes decode cleanly for Flash localize()
        im = Image.open(__import__("io").BytesIO(state.load_bytes("wrist.png", step=0)))
        assert im.size == (16, 16)
        assert callable(localize)
    finally:
        gate.set()
        state.close_artifacts()
    assert diag.is_file()
    assert diag_again.is_file()
    assert (
        tmp_path
        / "_history"
        / "revisions"
        / "steps"
        / "00"
        / "selected_pixel.png"
        / "00.rev0001.png"
    ).is_file()
