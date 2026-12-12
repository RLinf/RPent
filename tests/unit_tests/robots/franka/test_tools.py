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
    meta = {}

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
        [
            0.06531670324255999,
            0.02759950864247399,
            -0.1809718238822886,
        ]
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


def test_franka_primitives_raise_on_aborted_and_toolkit_live_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from PIL import Image

    from robots.franka.toolkit import FrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.tools.toolkit import ToolCancelled

    class _AbortEnv(FakeEnv):
        def __init__(self) -> None:
            super().__init__()
            self.aborted = False

        def abort_motion(self):
            self.aborted = True
            return {"ok": True, "abort_generation": 1}

        def get_live_frames(self):
            ext = np.full((1, 4, 4, 3), 200, dtype=np.uint8)
            ext[0, 0, 0] = [10, 20, 30]
            wrist = np.full((4, 4, 3), 50, dtype=np.uint8)
            return {"extra_view_images": ext, "main_images": wrist}

        def move_delta(self, value):
            _ = value
            return {"ok": False, "aborted": True, "status": "aborted"}

    env = _AbortEnv()
    cancelled = False

    def _chk():
        if cancelled:
            raise ToolCancelled("tool operation interrupted")

    prim = _primitives(env, check_cancelled=_chk)
    cancelled = True
    with pytest.raises(ToolCancelled):
        prim.move_delta([0.05, 0.0, 0.0])

    # FrankaToolkit live camera ordering [agentview, wrist] without horizontal flip & abort wiring.
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {"mock": True})
    tk = FrankaToolkit(
        runtime_kwargs={"env": env, "task_description": "pick corn"},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "state",
    )
    try:
        metas, pngs = tk.capture_live_observation_images()
        assert [m["camera"] for m in metas] == ["agentview", "wrist"]
        assert len(pngs) == 2
        with Image.open(io.BytesIO(pngs[0])) as img0:
            arr0 = np.asarray(img0)
            # Pixel (0, 0) was NOT flipped horizontally to (0, 3).
            assert tuple(arr0[0, 0]) == (10, 20, 30)
        tk.cancel_active_and_wait()
        assert env.aborted is True
    finally:
        tk.close()


def test_stateless_observations_and_replan(tmp_path, monkeypatch):
    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    env = FakeEnv()
    monkeypatch.setattr(
        env,
        "get_robot_state",
        lambda: {"raw_base_state": {"tcp_pose": np.array([0.5, 0, 0.2, 0, 0, 0, 1])}},
    )
    toolkit = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "lift",
            "stateless_grounder": None,
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
    )
    try:
        monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
        tools = {item.name: item for item in toolkit.list_tools()}
        assert set(tools["move_pose"].input_schema["properties"]) == {"position_xyz"}
        assert "query" not in tools["move_pose"].description
        initial = toolkit.execute_tool("observe", {})
        assert not initial.is_error
        assert initial.data["state"]["task"] == "lift"
        assert initial.data["state"]["robot"]["eef_position_world_m"] == [0.5, 0.0, 0.2]
        metadata, frames = toolkit.snapshot_observation_images()
        assert initial.images == frames
        assert initial.data["images"] == metadata
        assert [m["camera"] for m in metadata] == ["agentview", "wrist"]
        assert {m["observation_id"] for m in metadata} == {"0"}
        assert toolkit.execute_tool("ground", {"query": "block"}).is_error
        assert env.observation_calls == 1
        assert toolkit.refresh_observation_for_replan()
        state = toolkit.execute_tool("data_state", {}).data
        assert state["step_idx"] == 1
        assert env.observation_calls == 2
        assert not env.moves
        monkeypatch.setattr(
            env,
            "get_robot_state",
            lambda: {"raw_base_state": {"tcp_pose": [0.5, 0, 0.2, 0, 0, 0, 1]}},
        )
        assert toolkit.execute_tool("move_pose", {"position_xyz": [2, 0, 0.2]}).is_error
        assert not env.moves
        assert not toolkit.execute_tool(
            "move_pose", {"position_xyz": [0.51, 0, 0.2]}
        ).is_error
        np.testing.assert_allclose(env.moves[0], [0.01, 0, 0])
        assert not toolkit.execute_tool("set_gripper", {"open": False}).is_error
        assert env.gripper_open is False
        monkeypatch.setattr(env, "set_gripper", lambda **_: {"ok": False})
        for name, args in (
            ("set_gripper", {"open": True}),
            ("open_gripper", {}),
            ("close_gripper", {}),
        ):
            result = toolkit.execute_tool(name, args)
            assert result.is_error
            assert "did not confirm gripper arrival" in str(result.data)
        monkeypatch.setattr(env, "get_observation", lambda: {})
        toolkit.refresh_observation_for_replan()
        assert toolkit.execute_tool("observe", {}).is_error
    finally:
        toolkit.close()


def test_visual_move_reacquires_target_before_each_motion(tmp_path, monkeypatch):
    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    env = FakeEnv()
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    monkeypatch.setattr(
        env,
        "get_robot_state",
        lambda: {"raw_base_state": {"tcp_pose": [0.5, 0, 0.2, 0, 0, 0, 1]}},
    )
    steps = []
    points = iter(([0.51, 0, 0.2], [0.55, 0, 0.2], [2, 0, 0.2]))

    def locate(state, robot, anchor, selector, *, step):
        assert state.get(step).command == {"action": "locate_move_target"}
        steps.append(step)
        return np.array(next(points))

    monkeypatch.setattr("robots.franka.stateless.localize", locate)
    toolkit = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "lift",
            "stateless_grounder": object(),
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
    )
    try:
        monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
        tools = {item.name: item for item in toolkit.list_tools()}
        assert "target" in tools["move_pose"].input_schema["properties"]
        args = {"target": {"query": "corn", "offset_xyz": [0, 0, 0.05]}}
        for _ in range(2):
            assert not toolkit.execute_tool("move_pose", args).is_error
        assert steps[0] < steps[1]
        assert toolkit.execute_tool("move_pose", args).is_error
        assert toolkit.execute_tool(
            "move_pose", {**args, "position_xyz": [0, 0, 0]}
        ).is_error
        np.testing.assert_allclose(env.moves, [[0.01, 0, 0.05], [0.05, 0, 0.05]])
    finally:
        toolkit.close()


def test_stateless_ground_uses_named_view_and_same_step_depth(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    env = FakeEnv()
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    monkeypatch.setattr(
        env,
        "get_robot_state",
        lambda: {"raw_base_state": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]}},
    )
    monkeypatch.setattr(
        env,
        "get_camera_meta",
        lambda: {
            "observation_camera_map": {"main": "wrist_cam"},
            "cameras": {
                "wrist_cam": {"intrinsic_K": [[100, 0, 2], [0, 100, 2], [0, 0, 1]]}
            },
        },
    )
    fixtures = Path(__file__).parent / "fixtures"
    monkeypatch.setattr(
        "robots.franka.perception.get_perception_calibration_mapping",
        lambda: {
            "external": fixtures / "fr3_external_apriltag_eye_on_base.yaml",
            "wrist": fixtures / "fr3_wrist_apriltag_ee_eye_on_hand.yaml",
        },
    )
    selector = SimpleNamespace(
        ground=lambda image, query: SimpleNamespace(found=True, point_xy=(2, 2))
    )
    toolkit = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "lift",
            "stateless_grounder": selector,
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
    )
    try:
        grounded = toolkit.execute_tool(
            "ground", {"query": "green block", "camera": "wrist"}
        )
        expected = back_project(row=2, col=2, camera="wrist", state=toolkit.state).data[
            "point_base"
        ]
        assert grounded.data["world_xyz"] == pytest.approx(expected)
        assert grounded.data["step_idx"] == 0
        assert not env.moves
    finally:
        toolkit.close()


def test_native_stateless_reference_grasp_latch_and_ground(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PIL import Image

    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    env = FakeEnv()
    env.meta = {"backend": "native_fr3", "global_grasp_offset_base_m": [0.02, 0, 0]}
    env.get_robot_state = lambda: {
        "raw_base_state": {
            "tcp_pose": [0.4, 0, 0.2, 0, 0, 0, 1],
            "ee_pose": [0, 0, 0, 0, 0, 0, 1],
        }
    }
    intr = [[100, 0, 2], [0, 100, 2], [0, 0, 1]]
    env.get_camera_meta = lambda: {
        "observation_camera_map": {"main": "wrist", "extra_0": "external"},
        "cameras": {
            "wrist": {"image_only": True},
            "external": {
                "intrinsic_K": intr,
                "native_intrinsic_K": intr,
                "native_size": [16, 16],
                "distortion": [0] * 5,
                "offset_base_m": [0, 0.01, 0],
            },
        },
    }
    fixtures = Path(__file__).parent / "fixtures"
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    monkeypatch.setattr(
        "robots.franka.perception.get_perception_calibration_mapping",
        lambda: {"external": fixtures / "fr3_external_apriltag_eye_on_base.yaml"},
    )
    ref = tmp_path / "target.png"
    Image.new("RGB", (3, 4), "blue").save(ref)
    selector = SimpleNamespace(
        ground=lambda *_: SimpleNamespace(found=True, point_xy=(2, 2))
    )
    toolkit = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "lift",
            "stateless_grounder": selector,
            "reference_image": ref,
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "run",
    )
    try:
        obs = toolkit.execute_tool("observe", {})
        assert obs.data["images"][-1]["role"] == "task_reference"
        assert toolkit.execute_tool("data_read", {"ref": "reference.png"}).data[
            "__ndarray__"
        ]["shape"] == [4, 3, 3]
        assert toolkit.execute_tool("data_read", {"ref": "9/wrist.png"}).is_error
        assert (
            toolkit.execute_tool("data_read", {"ref": "0/camera_depth.npy"}).data[
                "__ndarray__"
            ]["dtype"]
            == "float32"
        )
        assert not toolkit.execute_tool("view_perception_setup", {}).is_error
        base = toolkit.execute_tool("ground", {"query": "block"}).data
        grasp = toolkit.execute_tool(
            "ground", {"query": "block", "intent": "pregrasp"}
        ).data
        np.testing.assert_allclose(
            grasp["world_xyz"], np.array(base["world_xyz"]) + [0.02, 0, 0]
        )
        from robots.franka.perception import load_calibration_bundle

        transform = load_calibration_bundle(require_wrist=False)["external"]["matrix"]
        np.testing.assert_allclose(
            base["world_xyz"],
            (transform @ [0.06, 0.06, 2, 1])[:3] + [0, 0.01, 0],
            atol=1e-4,
        )
        env.set_gripper = lambda **_: {"ok": False}
        assert toolkit.execute_tool("set_gripper", {"open": False}).is_error
        blocked = toolkit.execute_tool("move_delta", {"delta_xyz": [0, 0, 0.01]})
        assert blocked.data["motion_attempted"] is False
        assert not env.moves
        toolkit.execute_tool("observe", {})
        assert not toolkit.execute_tool(
            "move_delta", {"delta_xyz": [0, 0, 0.01]}
        ).is_error
    finally:
        toolkit.close()
