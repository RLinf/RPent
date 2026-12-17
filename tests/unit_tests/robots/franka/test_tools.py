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
        assert set(tools["move_pose"].input_schema["properties"]) == {
            "position_xyz",
            "quaternion_xyzw",
            "target_yaw",
        }
        assert "query" not in tools["move_pose"].description
        # Redundant legacy tools should not clutter the stateless tool surface.
        assert "open_gripper" not in tools
        assert "close_gripper" not in tools
        assert "back_project" not in tools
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
        assert not toolkit.execute_tool("set_gripper", {"mode": "open"}).is_error
        assert env.gripper_open is True
        assert not toolkit.execute_tool("set_gripper", {"mode": "close"}).is_error
        assert env.gripper_open is False
        monkeypatch.setattr(env, "set_gripper", lambda **_: {"ok": False})
        for name, args in (
            ("set_gripper", {"open": True}),
            ("set_gripper", {"mode": "close"}),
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
        frame = toolkit.dashboard_observation("", None)
        selection = toolkit.dashboard_observation(frame["id"], ("agentview", 2, 2))
        assert selection["xyz"] == pytest.approx(base["world_xyz"], abs=1e-4)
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


def test_back_project_robust_window_recovers_holes_and_rejects_flying_pixels(
    tmp_path: Path,
):
    state = EnvState(tmp_path)
    depth = np.full((10, 10), 0.85, dtype=np.float32)  # Background table at 0.85m
    # Foreground object (e.g. corn) occupies rows 3..6, cols 3..6 at 0.55m
    depth[3:7, 3:7] = 0.55
    # Center click sits on a ToF zero hole!
    depth[5, 5] = 0.0
    # Add one stray near flying pixel inside the 5x5 patch at 0.15m
    depth[4, 4] = 0.15
    with state.record_step(
        state={"raw_base_state": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]}}
    ) as step:
        state.save("wrist_depth.npy", depth, step=step)
        state.save(
            "camera_meta.json",
            {
                "observation_camera_map": {"main": "wrist_cam"},
                "cameras": {
                    "wrist_cam": {"intrinsic_K": [[100, 0, 5], [0, 100, 5], [0, 0, 1]]}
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
        # Click on zero-hole center: recovers 0.55m foreground cleanly.
        res_hole = back_project(row=5, col=5, camera="wrist", state=state).data
        assert res_hole["depth_m"] == pytest.approx(0.55, abs=1e-4)
        # Click right on object silhouette (row=6, col=6, half table 0.85m / half corn 0.55m):
        # foreground cluster filter snaps to corn surface 0.55m instead of table 0.85m!
        res_edge = back_project(row=6, col=6, camera="wrist", state=state).data
        assert res_edge["depth_m"] == pytest.approx(0.55, abs=1e-4)
        assert res_edge["depth_source"] == "window_5x5"
    finally:
        set_robot_config_path(None)


@pytest.mark.parametrize("missing", [0.0, np.nan, np.inf, -1.0])
def test_back_project_native_resolution_depth_holes(tmp_path: Path, missing: float):
    state = EnvState(tmp_path)
    invalid_depth = np.full((40, 40), missing, dtype=np.float32)
    with state.record_step(
        state={"raw_base_state": {"tcp_pose": [0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]}}
    ) as step:
        state.save("wrist_depth.npy", invalid_depth, step=step)
        state.save(
            "camera_meta.json",
            {
                "observation_camera_map": {"main": "wrist_cam"},
                "cameras": {
                    "wrist_cam": {
                        "intrinsic_K": [[100, 0, 10], [0, 100, 10], [0, 0, 1]],
                        "rgb_size": [20, 20],
                    }
                },
            },
            step=step,
        )

    config = tmp_path / "robot_config.yaml"
    fixtures = Path(__file__).parent / "fixtures"
    config.write_text(
        "workspace:\n"
        "  ee_pose_limit_min: [0.1, -0.5, 0.03, 3.0, -0.1, -1.0]\n"
        "  ee_pose_limit_max: [1.0, 0.5, 0.6, 3.3, 0.1, 2.0]\n"
        "perception:\n"
        "  calibration:\n"
        f"    external: {fixtures / 'fr3_external_apriltag_eye_on_base.yaml'}\n"
        f"    wrist: {fixtures / 'fr3_wrist_apriltag_ee_eye_on_hand.yaml'}\n"
    )
    set_robot_config_path(config)
    try:
        # Even when the ray intersects the workspace, missing depth gives no target.
        result = back_project(row=10, col=10, camera="wrist", state=state).data
        assert "no valid depth" in result["error"]
        assert "point_base" not in result
        assert "world_xyz" not in result

        # A smaller hole still resolves using measured depth from the 11x11 window.
        hole_depth = np.full((40, 40), 0.62, dtype=np.float32)
        hole_depth[16:25, 16:25] = 0.0
        state.save("wrist_depth.npy", hole_depth, step=0)
        res_exp = back_project(row=10, col=10, camera="wrist", state=state).data
        assert res_exp["depth_m"] == pytest.approx(0.62, abs=1e-4)
        assert res_exp["depth_source"] == "expanded_window_11x11"
    finally:
        set_robot_config_path(None)


def test_stateless_move_pose_dispatches_native_pose(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    class NativeEnv(FakeEnv):
        meta = {"backend": "native_fr3"}
        move_pose = Mock(return_value={"ok": True})

        def get_robot_state(self):
            return {"raw_base_state": super().get_robot_state()}

    env = NativeEnv()
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    toolkit = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "align with the handle",
            "stateless_grounder": None,
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
    )
    try:
        xyz = [0.52, 0.0, 0.2]
        result = toolkit.execute_tool(
            "move_pose", {"position_xyz": xyz, "target_yaw": np.pi / 2}
        )
        assert not result.is_error
        env.move_pose.assert_called_once_with(
            xyz, quaternion_xyzw=pytest.approx([0, 0, 2**-0.5, 2**-0.5])
        )
        assert not env.moves and not env.rotations

        # Cancellation during the state read must prevent dispatch.
        from rpent.tools.toolkit import ToolCancelled

        read_state = env.get_robot_state

        def cancel_before_dispatch():
            state = read_state()
            monkeypatch.setattr(
                toolkit, "raise_if_cancelled", Mock(side_effect=ToolCancelled("stop"))
            )
            return state

        monkeypatch.setattr(env, "get_robot_state", cancel_before_dispatch)
        with pytest.raises(ToolCancelled):
            toolkit.move_pose(position_xyz=xyz)
        assert env.move_pose.call_count == 1
    finally:
        toolkit.close()


def test_stateless_move_pose_with_orientation_and_symmetry(tmp_path, monkeypatch):
    from scipy.spatial.transform import Rotation

    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    env = FakeEnv()
    # The shared Franka client exposes move_pose even for an RLinf server.
    env.move_pose = lambda *args, **kwargs: pytest.fail("Unsupported RPC")
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    monkeypatch.setattr(
        env,
        "get_robot_state",
        lambda: {
            "raw_base_state": {
                "tcp_pose": [0.5, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0],
                "gripper_open": True,
            }
        },
    )
    toolkit = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "align and grasp",
            "stateless_grounder": None,
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
    )
    try:
        toolkit._workspace = {
            "ee_pose_limit_min": [-1.0, -1.0, -1.0, -3.14, -3.14, -3.14],
            "ee_pose_limit_max": [1.0, 1.0, 1.0, 3.14, 3.14, 3.14],
        }
        monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
        res = toolkit.execute_tool(
            "move_pose",
            {"position_xyz": [0.52, 0.0, 0.2], "target_yaw": 2.9},
        )
        assert not res.is_error
        # 2.9 rad (~166 deg) with open parallel jaw canonicalizes by pi to ~-0.24 rad.
        assert res.data["result"]["symmetry_flipped"] is True
        assert abs(float(env.rotations[0][2])) < 0.3
        # Reject passing both quaternion_xyzw and target_yaw.
        bad = toolkit.execute_tool(
            "move_pose",
            {
                "position_xyz": [0.52, 0.0, 0.2],
                "target_yaw": 0.5,
                "quaternion_xyzw": Rotation.identity().as_quat().tolist(),
            },
        )
        assert bad.is_error
    finally:
        toolkit.close()


def test_stateless_move_pose_non_native_uses_workspace_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from scipy.spatial.transform import Rotation

    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    env = FakeEnv()
    env.move_pose = lambda *args, **kwargs: pytest.fail("Unsupported RPC")
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    monkeypatch.setattr(
        env,
        "get_robot_state",
        lambda: {
            "raw_base_state": {
                "tcp_pose": [0.5, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0],
                "gripper_open": True,
            }
        },
    )
    toolkit = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "align within yaw bounds",
            "stateless_grounder": None,
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
    )
    try:
        # Restrict yaw to [-2.5, 0.5] and pass yaw=1.2 rad (~69 deg < 100 deg threshold)
        # so Rule 2 does not fire and only Rule 1 (is_within_workspace) triggers the flip
        # to 1.2 - pi (~-1.94 rad), which is inside [-2.5, 0.5].
        toolkit._workspace = {
            "ee_pose_limit_min": [-1.0, -1.0, -1.0, -3.14, -3.14, -2.5],
            "ee_pose_limit_max": [1.0, 1.0, 1.0, 3.14, 3.14, 0.5],
        }
        monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
        res = toolkit.execute_tool(
            "move_pose",
            {
                "position_xyz": [0.52, 0.0, 0.2],
                "quaternion_xyzw": Rotation.from_euler("z", 1.2).as_quat().tolist(),
            },
        )
        assert not res.is_error
        assert res.data["result"]["symmetry_flipped"] is True
        assert -2.5 <= float(env.rotations[0][2]) <= 0.5

        from robots.franka.native.symmetry import rotation_within_workspace

        np_workspace = {
            "ee_pose_limit_min": np.array([-1.0, -1.0, -1.0, -3.14, -3.14, -2.5]),
            "ee_pose_limit_max": np.array([1.0, 1.0, 1.0, 3.14, 3.14, 0.5]),
        }
        assert not rotation_within_workspace(
            Rotation.from_euler("z", 1.2), np_workspace
        )
        assert rotation_within_workspace(Rotation.from_euler("z", -1.94), np_workspace)
    finally:
        toolkit.close()


def test_native_panel_dispatches_through_franka_toolkit(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from fastapi.testclient import TestClient

    from robots.franka.native.panel import panel_state
    from robots.franka.stateless import StatelessFrankaToolkit
    from rpent.dashboard.events import RunStartedEvent
    from rpent.dashboard.server import DashboardServer

    env = FakeEnv()
    env.meta = {"backend": "native_fr3"}
    env.move_pose = Mock(return_value={"ok": True})
    env.get_robot_state = lambda: {
        "raw_base_state": {
            "tcp_pose": [0.5, 0, 0.2, 0, 0, 0, 1],
            "gripper_open": env.gripper_open,
        }
    }
    monkeypatch.setattr("robots.franka.toolkit.fingerprint", lambda: {})
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    state = panel_state(tmp_path)
    tk = StatelessFrankaToolkit(
        runtime_kwargs={
            "env": env,
            "task_description": "test",
            "stateless_grounder": None,
        },
        dashboard_events=state,
        memory=None,
        state_output_dir=tmp_path,
    )
    state.bind_toolkit(tk)
    state.emit(RunStartedEvent())
    state.set_planner_activity("idle", accepting_input=False)
    try:
        client = TestClient(DashboardServer(state=state, cua_panel=True)._app)
        base = "/api/session/"
        data = client.get(base + "panel").json()
        assert data["pose"][:3] == [0.5, 0, 0.2]
        assert set(data["images"]) == {"wrist", "agentview"}
        assert not env.moves and not env.rotations
        env.move_pose.assert_not_called()
        assert {
            p["name"] for p in client.get(base + "primitives").json()["primitives"]
        } == {"move_pose", "move_delta", "rotate_delta", "set_gripper"}

        def send(name, **kwargs):
            return client.post(
                base + "primitive",
                json={
                    "name": name,
                    "arguments": kwargs,
                    "panel_session": data["session"],
                },
            )

        assert send("move_pose", position_xyz=[0.52, 0, 0.2]).status_code == 200
        env.move_pose.assert_called_once_with([0.52, 0, 0.2], quaternion_xyzw=None)
        assert send("move_delta", delta_xyz=[0.01, 0, 0]).status_code == 200
        assert env.moves[-1] == pytest.approx([0.01, 0, 0])
        assert send("rotate_delta", delta_rpy=[0, 0, 0.1]).status_code == 200
        assert env.rotations[-1] == pytest.approx([0, 0, 0.1])
        assert send("set_gripper", open=False).status_code == 200
        assert not env.gripper_open
        assert send("finish").status_code == 403
        assert (
            client.get(
                base + "panel",
                params={
                    "session": data["session"],
                    "previous": data["id"],
                    "camera": "wrist",
                    "x": 1,
                    "y": 1,
                },
            ).status_code
            == 422
        )
    finally:
        state.unbind_toolkit(tk)
        tk.close()
