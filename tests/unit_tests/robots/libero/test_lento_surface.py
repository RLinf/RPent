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

"""Offline unit tests for LIBERO's Lento five-primitive surface, observation cache, and prompts."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from components.models.molmo.client import MolmoClient, MolmoResult
from components.tools.lento.state_format import NDARRAY_WIRE_KEY, decode_ndarray_wire
from robots.libero.lento.motion import pitch_of_quat, wrap_angle, yaw_of_quat
from robots.libero.lento.observation import (
    STATE_SCHEMA,
    ObservationRefs,
    backproject_depth_to_world,
    convert_libero_rgbd,
    opengl_depth_to_metric,
)
from robots.libero.lento.prompts import code_system_prompt
from robots.libero.lento.surface import LentoLiberoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.inference.transport import RoleRpcTransport
from rpent.prompt.utils import format_prompt
from rpent.utils import templates


@pytest.fixture(autouse=True)
def _stub_output_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )


EXPECTED_LENTO_TOOLS = {
    "move_pose",
    "move_delta",
    "set_gripper",
    "ground",
    "finish",
    "data_state",
    "data_read",
    "observe",
}


class FakeLiberoEnv:
    """Deterministic simulator stub for XR3 offline contract tests."""

    def __init__(
        self,
        *,
        image_size: int = 16,
        task_language: str = "pick up the alphabet soup and place it in the basket",
        stall: bool = False,
        success_after_steps: int | None = None,
        truncate_after_steps: int | None = None,
    ) -> None:
        self.image_size = image_size
        self.task_language = task_language
        self.stall = stall
        self.success_after_steps = success_after_steps
        self.truncate_after_steps = truncate_after_steps
        self.terminated = False
        self.truncated = False
        self.native_success = False
        self.return_all_frames = False
        self.pos = np.array([0.0, 0.0, 0.40], dtype=np.float64)
        # Default gripper-down pose (pitch=0, yaw=0).
        self.rot = Rotation.from_euler("x", np.pi)
        self.gripper_qpos = np.array([0.04, -0.04], dtype=np.float64)
        self.actions: list[np.ndarray] = []
        self.render_calls: list[tuple[str, int, int, bool]] = []
        self.meta_calls: list[tuple[str, int, int]] = []
        self.last_obs: dict[str, Any] = self._obs()

    def _obs(self) -> dict[str, Any]:
        states = np.zeros(8, dtype=np.float32)
        states[:3] = self.pos
        states[6:8] = self.gripper_qpos
        return {
            "main_images": np.zeros((16, 16, 3), dtype=np.uint8),
            "wrist_images": np.zeros((16, 16, 3), dtype=np.uint8),
            "states": states,
            "task_descriptions": self.task_language,
        }

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.terminated = False
        self.truncated = False
        self.native_success = False
        self.last_obs = self._obs()
        return self.last_obs, {}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict]:
        act = np.asarray(action, dtype=np.float64).copy()
        self.actions.append(act)
        if not self.stall:
            self.pos = self.pos + act[:3] * 0.05
            # XR3 uses / 0.10 scaling; step rotates by act[3:6] * 0.10 to converge cleanly.
            rotvec = act[3:6] * 0.10
            if np.linalg.norm(rotvec) > 0:
                self.rot = Rotation.from_rotvec(rotvec) * self.rot
        if act[6] > 0:
            self.gripper_qpos = np.array([0.01, -0.01], dtype=np.float64)
        elif act[6] < 0:
            self.gripper_qpos = np.array([0.04, -0.04], dtype=np.float64)
        if (
            self.success_after_steps is not None
            and len(self.actions) >= self.success_after_steps
        ):
            self.native_success = True
            self.terminated = True
        if (
            self.truncate_after_steps is not None
            and len(self.actions) >= self.truncate_after_steps
        ):
            self.truncated = True
        self.last_obs = self._obs()
        return (
            self.last_obs,
            float(self.native_success),
            self.terminated,
            self.truncated,
            {},
        )

    def raw_obs(self) -> dict[str, Any]:
        return {
            "robot0_eef_pos": self.pos.copy(),
            "robot0_eef_quat": self.rot.as_quat().copy(),
            "robot0_gripper_qpos": self.gripper_qpos.copy(),
            "secret_object_pos": np.array([0.1, 0.2, 0.3]),
        }

    def get_task_language(self) -> str:
        return self.task_language

    def check_success(self) -> bool:
        return self.native_success

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 512,
        width: int = 512,
        depth: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        self.render_calls.append((camera_name, height, width, depth))
        # Bottom-up RGB with row index encoded in red channel and col in green channel.
        rr, cc = np.mgrid[0:height, 0:width]
        # Top row in top-down corresponds to bottom-up row = height - 1.
        rgb_top_down = np.zeros((height, width, 3), dtype=np.uint8)
        rgb_top_down[..., 0] = (rr * 255 // max(height - 1, 1)).astype(np.uint8)
        rgb_top_down[..., 1] = (cc * 255 // max(width - 1, 1)).astype(np.uint8)
        rgb_top_down[..., 2] = 10 if camera_name == "agentview" else 200
        rgb_bottom_up = rgb_top_down[::-1].copy()
        if not depth:
            return rgb_bottom_up

        # Metric depth = 1.0 m everywhere except top-down pixel (row=0, col=0) which is 0 (invalid)
        # and top-down pixel (row=2, col=5) which has distinct depth 1.5 m.
        near, far = 0.05, 10.0
        metric_top_down = np.full((height, width), 1.0, dtype=np.float32)
        if height > 2 and width > 5:
            metric_top_down[2, 5] = 1.5
        # Invert metric = near / (1 - d * (1 - near / far)) -> d = (1 - near / metric) / (1 - near / far)
        d_top_down = (1.0 - near / metric_top_down) / (1.0 - near / far)
        d_bottom_up = d_top_down[::-1].astype(np.float32)
        return rgb_bottom_up, d_bottom_up

    def get_camera_meta(
        self,
        camera_name: str = "agentview",
        height: int = 512,
        width: int = 512,
    ) -> dict[str, Any]:
        self.meta_calls.append((camera_name, height, width))
        f = float(height)
        k = [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]]
        # Identity optical-to-world with known translation (already OpenCV optical frame).
        ext = np.eye(4, dtype=np.float64)
        ext[:3, 3] = [0.2, -0.1, 0.5] if camera_name == "agentview" else self.pos
        return {
            "camera_name": camera_name,
            "height": height,
            "width": width,
            "intrinsic_K": k,
            "extrinsic_cam2world": ext.tolist(),
            "depth_near": 0.05,
            "depth_far": 10.0,
        }


def _make_toolkit(
    tmp_path: Path,
    env: FakeLiberoEnv | None = None,
    *,
    pointing_mode: str = "pixel",
    molmo_client: Any = None,
    image_size: int = 16,
    runtime_kwargs_extra: dict[str, Any] | None = None,
) -> tuple[LentoLiberoToolkit, FakeLiberoEnv]:
    fake_env = env or FakeLiberoEnv(image_size=image_size)
    runtime_kwargs: dict[str, Any] = {"env": fake_env}
    if molmo_client is not None:
        runtime_kwargs["molmo_client"] = molmo_client
    if runtime_kwargs_extra:
        runtime_kwargs.update(runtime_kwargs_extra)
    tk = LentoLiberoToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode=pointing_mode,  # type: ignore[arg-type]
        image_size=image_size,
        state_output_dir=tmp_path / "state",
    )
    return tk, fake_env


# ---------------------------------------------------------------------------
# 1. Depth conversion, vertical flip, back-projection, and [col, row] convention
# ---------------------------------------------------------------------------


def test_depth_conversion_flip_and_integer_backprojection():
    near, far = 0.1, 5.0
    # OpenGL bottom-up: row 0 is bottom of image, row 3 is top of image.
    rgb_bu = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb_bu[3, 4] = [255, 10, 20]  # Top-down (row=0, col=4)
    d_target_top = (1.0 - near / 2.0) / (1.0 - near / far)
    d_target_bot = (1.0 - near / 0.5) / (1.0 - near / far)
    depth_bu = np.full((4, 6), d_target_bot, dtype=np.float32)
    depth_bu[3, 4] = d_target_top  # Top-down (row=0, col=4) -> 2.0 m

    metric_bu = opengl_depth_to_metric(depth_bu, depth_near=near, depth_far=far)
    assert metric_bu[3, 4] == pytest.approx(2.0, rel=1e-5)
    assert metric_bu[0, 0] == pytest.approx(0.5, rel=1e-5)

    fx, fy, cx, cy = 10.0, 20.0, 3.0, 2.0
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, 3] = [1.0, -2.0, 0.5]
    meta = {
        "intrinsic_K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "extrinsic_cam2world": extrinsic.tolist(),
        "depth_near": near,
        "depth_far": far,
    }
    rgb_td, depth_td, world_xyz, _, _ = convert_libero_rgbd(rgb_bu, depth_bu, meta)

    # Top-down row 0, col 4 corresponds to bottom-up row 3, col 4.
    assert rgb_td[0, 4].tolist() == [255, 10, 20]
    assert depth_td[0, 4] == pytest.approx(2.0, rel=1e-5)
    # Integer pixel index (no +0.5): x_cam=(4-3)*2/10=0.2, y_cam=(0-2)*2/20=-0.2, z_cam=2.0
    # Plus translation [1.0, -2.0, 0.5] -> [1.2, -2.2, 2.5] (no second optical flip!).
    np.testing.assert_allclose(world_xyz[0, 4], [1.2, -2.2, 2.5], atol=1e-5)

    # Zero depth becomes NaN.
    zero_depth = depth_td.copy()
    zero_depth[1, 1] = 0.0
    xyz_zero = backproject_depth_to_world(zero_depth, meta["intrinsic_K"], extrinsic)
    assert np.isnan(xyz_zero[1, 1]).all()


# ---------------------------------------------------------------------------
# 2. Registered tool surface, observe, data_state, data_read ndarray encoding
# ---------------------------------------------------------------------------


def test_lento_surface_registers_exact_eight_tools_and_observe_contract(tmp_path):
    tk, env = _make_toolkit(tmp_path, image_size=16)
    tools = {t.name: t for t in tk.list_tools()}
    assert set(tools) == EXPECTED_LENTO_TOOLS
    assert tools["observe"].readonly is True
    assert tools["data_state"].readonly is True
    assert tools["data_read"].readonly is True
    assert tools["ground"].readonly is True
    assert tools["finish"].readonly is True
    assert tools["move_pose"].readonly is False
    assert tools["move_delta"].readonly is False
    assert tools["set_gripper"].readonly is False

    # Initial capture rendered agentview + robot0_eye_in_hand once (2 render calls).
    assert len(env.render_calls) == 2
    assert [c[0] for c in env.render_calls] == ["agentview", "robot0_eye_in_hand"]

    # observe() is purely read-only: no extra render or step calls.
    obs_res = tk.execute_tool("observe", {})
    assert not obs_res.is_error
    assert len(env.render_calls) == 2
    assert env.actions == []
    assert len(obs_res.images) == 2
    assert obs_res.data["images"] == [
        {
            "camera": "agentview",
            "observation_id": obs_res.data["state"]["observation_id"],
            "width": 16,
            "height": 16,
        },
        {
            "camera": "wrist",
            "observation_id": obs_res.data["state"]["observation_id"],
            "width": 16,
            "height": 16,
        },
    ]
    # Verify PNG images are valid top-down RGB (red increases downward).
    im_agent = np.asarray(Image.open(io.BytesIO(obs_res.images[0])))
    im_wrist = np.asarray(Image.open(io.BytesIO(obs_res.images[1])))
    assert im_agent.shape == (16, 16, 3)
    assert im_wrist.shape == (16, 16, 3)
    assert int(im_agent[0, 0, 0]) == 0 and int(im_agent[-1, 0, 0]) == 255
    assert int(im_agent[0, 0, 2]) == 10 and int(im_wrist[0, 0, 2]) == 200

    state = obs_res.data["state"]
    assert state["schema"] == STATE_SCHEMA
    assert state["task"] == env.task_language
    assert state["available_primitives"] == [
        "move_pose",
        "move_delta",
        "set_gripper",
        "ground",
        "finish",
    ]
    assert state["pointing_mode"] == "pixel"
    assert state["observation_id"].startswith("sensor_")
    assert state["semantic_map"] is None
    assert state["measurements"] == []
    assert state["actions_executed"] == 0
    assert state["task_success"] is False
    assert state["environment_terminal"] is False
    assert "step_feedback" not in state
    assert "object_names" not in state
    assert state["robot"]["contact"] == {"available": False}
    assert state["robot"]["control_steps"] == 0
    assert len(state["observation_refs"]) == 8

    # data_state() also does not step or re-render.
    ds = tk.execute_tool("data_state", {})
    assert not ds.is_error
    assert len(env.render_calls) == 2
    assert ds.data["observation_id"] == state["observation_id"]

    # data_read(ref) works with both string token and entry dict and encodes __ndarray__.
    wfc_ref = next(
        r
        for r in state["observation_refs"]
        if r["camera"] == "agentview" and r["kind"] == "world_from_camera"
    )
    depth_ref = next(
        r
        for r in state["observation_refs"]
        if r["camera"] == "agentview" and r["kind"] == "depth"
    )
    raw_wfc = tk.execute_tool("data_read", {"ref": wfc_ref["ref"]})
    assert NDARRAY_WIRE_KEY in raw_wfc.data
    arr_wfc = decode_ndarray_wire(raw_wfc.data)
    assert arr_wfc.shape == (4, 4)
    np.testing.assert_allclose(arr_wfc[:3, 3], [0.2, -0.1, 0.5])

    raw_depth = tk.execute_tool("data_read", {"ref": depth_ref})
    arr_depth = decode_ndarray_wire(raw_depth.data)
    assert arr_depth.shape == (16, 16)
    assert arr_depth[2, 5] == pytest.approx(1.5, rel=1e-4)

    # Unknown ref returns error.
    bad = tk.execute_tool("data_read", {"ref": "nonexistent"})
    assert bad.is_error


def test_observation_cache_accepts_list_from_http_rpc_render_camera(tmp_path):
    class ListRenderEnv(FakeLiberoEnv):
        def render_camera(self, *args: Any, **kwargs: Any) -> Any:
            res = super().render_camera(*args, **kwargs)
            return list(res) if isinstance(res, tuple) else res

    tk, _ = _make_toolkit(tmp_path, env=ListRenderEnv(image_size=16), image_size=16)
    obs = tk.execute_tool("observe", {})
    assert not obs.is_error
    assert len(obs.images) == 2


# ---------------------------------------------------------------------------
# 3. Pixel grounding: [col, row] order & stale observation_id rejection
# ---------------------------------------------------------------------------


def test_pixel_grounding_col_row_and_stale_observation_rejection(tmp_path):
    tk, env = _make_toolkit(tmp_path, image_size=16)
    obs_id = tk.execute_tool("data_state", {}).data["observation_id"]
    renders_before = len(env.render_calls)

    # Top-down pixel (row=2, col=5) -> pixel_xy=[5, 2], depth=1.5m.
    res = tk.execute_tool(
        "ground",
        {
            "pixel_xy": [5, 2],
            "observation_id": obs_id,
            "camera": "agentview",
            "explanation": "Locate the test pixel on the surface.",
        },
    )
    assert not res.is_error
    assert len(env.render_calls) == renders_before  # read-only cache
    r = res.data["result"]
    assert r["status"] == "completed"
    assert r["found"] is True
    assert r["pixel_xy"] == [5, 2]
    assert r["motion_attempted"] is False
    # fx=fy=16, cx=cy=8, z=1.5, ext_t=[0.2, -0.1, 0.5]
    expected_xyz = [0.2 + (5 - 8) * 1.5 / 16.0, -0.1 + (2 - 8) * 1.5 / 16.0, 0.5 + 1.5]
    np.testing.assert_allclose(r["world_xyz"], expected_xyz, atol=1e-4)
    assert len(res.data["state"]["measurements"]) == 1

    # Stale observation_id -> localization_failed, not an exception.
    stale = tk.execute_tool(
        "ground",
        {
            "pixel_xy": [5, 2],
            "observation_id": "sensor_stale_id",
            "camera": "agentview",
        },
    )
    assert not stale.is_error
    assert stale.data["result"]["status"] == "localization_failed"
    assert "stale" in stale.data["result"]["error"]

    # Out of bounds pixel -> localization_failed.
    oob = tk.execute_tool(
        "ground",
        {"pixel_xy": [99, 2], "observation_id": obs_id, "camera": "agentview"},
    )
    assert oob.data["result"]["status"] == "localization_failed"


# ---------------------------------------------------------------------------
# 4. move_pose: xyz, target+offset, quaternion_xyzw, pitch/yaw, gripper="hold", tol
# ---------------------------------------------------------------------------


def test_move_pose_target_offset_and_gripper_hold(tmp_path):
    tk, env = _make_toolkit(tmp_path, image_size=16)
    obs0 = tk.execute_tool("data_state", {}).data["observation_id"]

    res = tk.execute_tool(
        "move_pose",
        {
            "target": {
                "pixel_xy": [8, 8],
                "observation_id": obs0,
                "camera": "agentview",
                "offset_xyz": [0.0, 0.0, -1.0],
            },
            "gripper": "hold",
            "explanation": "Move above center pixel while holding grip.",
        },
    )
    assert not res.is_error
    r = res.data["result"]
    assert r["status"] == "completed"
    assert r["native_tool"] == "move_to"
    assert r["motion_attempted"] is True
    assert r["grounding"]["found"] is True
    assert r["observation_id"] != obs0  # fresh boundary observation captured
    # Center pixel [8, 8] has world_xyz=[0.2, -0.1, 1.5]; plus offset [0, 0, -1.0] -> [0.2, -0.1, 0.5].
    np.testing.assert_allclose(
        r["execution"]["final_eef_pos"], [0.2, -0.1, 0.5], atol=0.012
    )
    assert all(act[6] == 0.0 for act in env.actions)  # gripper="hold" -> 0.0

    # Stale observation_id in move_pose.target -> localization_failed without motion.
    actions_before = len(env.actions)
    stale = tk.execute_tool(
        "move_pose",
        {"target": {"pixel_xy": [8, 8], "observation_id": obs0, "camera": "agentview"}},
    )
    assert stale.data["result"]["status"] == "localization_failed"
    assert stale.data["result"]["motion_attempted"] is False
    assert len(env.actions) == actions_before


def test_move_pose_quaternion_and_pitch_yaw_and_tolerance_failure(tmp_path):
    tk, env = _make_toolkit(tmp_path, image_size=16)
    # Rotate in place with full SO(3) unit quaternion (omit xyz/target).
    goal_rot = Rotation.from_rotvec([0.0, 0.25, 0.0]) * env.rot
    q_goal = goal_rot.as_quat().tolist()
    res = tk.execute_tool(
        "move_pose",
        {"quaternion_xyzw": q_goal, "gripper": "hold"},
    )
    r = res.data["result"]
    assert r["status"] == "completed"
    assert r["native_tool"] == "move_pose"
    assert r["orientation_error_rad"]["geodesic"] < 0.05

    # Absolute target_pitch + target_yaw.
    res_py = tk.execute_tool(
        "move_pose",
        {"xyz": [0.05, 0.0, 0.40], "target_pitch": 0.2, "target_yaw": -0.3},
    )
    r_py = res_py.data["result"]
    assert r_py["status"] == "completed"
    assert abs(r_py["orientation_error_rad"]["target_pitch"]) < 0.05
    assert abs(r_py["orientation_error_rad"]["target_yaw"]) < 0.05

    # Mutual exclusion & non-unit quaternion -> argument_error (no exception).
    bad_mix = tk.execute_tool(
        "move_pose",
        {"quaternion_xyzw": q_goal, "target_pitch": 0.1},
    )
    assert bad_mix.data["result"]["status"] == "argument_error"
    bad_q = tk.execute_tool("move_pose", {"quaternion_xyzw": [1.0, 1.0, 0.0, 0.0]})
    assert bad_q.data["result"]["status"] == "argument_error"

    # Stalled robot -> exceeds tol -> execution_failed.
    stalled_env = FakeLiberoEnv(image_size=16, stall=True)
    tk_stall, _ = _make_toolkit(tmp_path / "stall", env=stalled_env, image_size=16)
    failed = tk_stall.execute_tool(
        "move_pose", {"xyz": [0.2, 0.0, 0.4], "max_steps": 3}
    )
    assert failed.data["result"]["status"] == "execution_failed"
    assert failed.data["result"]["execution"]["final_dist_m"] > 0.012


# ---------------------------------------------------------------------------
# 5. move_delta: translation, rotation_vector_world (Exp(v)@R_start), delta_pitch/yaw
# ---------------------------------------------------------------------------


def test_move_delta_translation_and_rotation_vector_and_pitch_yaw(tmp_path):
    tk, env = _make_toolkit(tmp_path, image_size=16)
    start_pos = env.pos.copy()

    # Pure translation.
    res = tk.execute_tool("move_delta", {"dxyz": [0.05, -0.02, 0.03]})
    r = res.data["result"]
    assert r["status"] == "completed"
    assert r["native_tool"] == "move_delta"
    np.testing.assert_allclose(env.pos, start_pos + [0.05, -0.02, 0.03], atol=0.003)

    # dxyz > 0.30 m rejected as argument_error without moving.
    too_far = tk.execute_tool("move_delta", {"dxyz": [0.35, 0.0, 0.0]})
    assert too_far.data["result"]["status"] == "argument_error"
    assert too_far.data["result"]["motion_attempted"] is False

    # World-axis rotation_vector_world: R_goal = Exp(v) @ R_start.
    r_start = env.rot
    rotvec = [0.0, 0.2, -0.1]
    expected_goal = Rotation.from_rotvec(rotvec) * r_start
    res_rot = tk.execute_tool(
        "move_delta",
        {"dxyz": [0.0, 0.0, 0.02], "rotation_vector_world": rotvec},
    )
    assert res_rot.data["result"]["status"] == "completed"
    assert res_rot.data["result"]["native_tool"] == "move_pose"
    angle_err = (expected_goal * env.rot.inv()).magnitude()
    assert angle_err < 0.05

    # Relative delta_pitch + delta_yaw (with dxyz omitted).
    p0 = pitch_of_quat(env.rot.as_quat())
    y0 = yaw_of_quat(env.rot.as_quat())
    res_py = tk.execute_tool("move_delta", {"delta_pitch": 0.15, "delta_yaw": -0.1})
    assert res_py.data["result"]["status"] == "completed"
    assert abs(pitch_of_quat(env.rot.as_quat()) - (p0 + 0.15)) < 0.05
    assert abs(yaw_of_quat(env.rot.as_quat()) - (y0 - 0.1)) < 0.05


# ---------------------------------------------------------------------------
# 6. set_gripper, finish, and terminal semantics
# ---------------------------------------------------------------------------


def test_set_gripper_finish_and_terminal_semantics(tmp_path):
    tk, env = _make_toolkit(tmp_path, image_size=16)

    # set_gripper closes for default 5 steps.
    grip = tk.execute_tool("set_gripper", {"gripper": 1.0})
    assert grip.data["result"]["status"] == "completed"
    assert grip.data["result"]["execution"]["steps_used"] == 5
    assert len(env.actions) == 5
    assert "_finish" not in grip.data

    # finish(status="success") when native check_success() is False -> task_not_complete, NOT terminal.
    not_done = tk.execute_tool(
        "finish", {"status": "success", "summary": "claimed early"}
    )
    assert not_done.data["result"]["status"] == "task_not_complete"
    assert not_done.data["result"]["task_success"] is False
    assert "_finish" not in not_done.data
    assert tk.solved() is False

    # finish(status="stuck") -> finish_requested terminal.
    stuck = tk.execute_tool("finish", {"status": "stuck", "summary": "cannot reach"})
    assert stuck.data["result"]["status"] == "completed"
    assert stuck.data["_finish"] is True
    assert stuck.data["status"] == "stuck"
    assert stuck.data["stop_reason"] == "finish_requested"

    # Motion triggering native check_success() -> native_task_success terminal.
    env_ok = FakeLiberoEnv(image_size=16, success_after_steps=1)
    tk_ok, _ = _make_toolkit(tmp_path / "ok", env=env_ok, image_size=16)
    win = tk_ok.execute_tool("set_gripper", {"gripper": -1.0, "steps": 3})
    assert win.data["_finish"] is True
    assert win.data["status"] == "success"
    assert win.data["stop_reason"] == "native_task_success"
    assert tk_ok.solved() is True

    # Environment truncation without success -> environment_terminal.
    env_trunc = FakeLiberoEnv(image_size=16, truncate_after_steps=1)
    tk_trunc, _ = _make_toolkit(tmp_path / "trunc", env=env_trunc, image_size=16)
    end = tk_trunc.execute_tool("set_gripper", {"gripper": -1.0, "steps": 3})
    assert end.data["_finish"] is True
    assert end.data["status"] == "failure"
    assert end.data["stop_reason"] == "environment_terminal"

    # finish(status="success") when native check_success() is already True -> finish_requested.
    env_ready = FakeLiberoEnv(image_size=16)
    tk_ready, _ = _make_toolkit(tmp_path / "ready", env=env_ready, image_size=16)
    env_ready.native_success = True
    done = tk_ready.execute_tool("finish", {"status": "success", "summary": "done!"})
    assert done.data["result"]["status"] == "completed"
    assert done.data["result"]["task_success"] is True
    assert done.data["_finish"] is True
    assert done.data["status"] == "success"
    assert done.data["stop_reason"] == "finish_requested"


def test_observe_expires_previous_turn_observation_refs(tmp_path):
    tk, _ = _make_toolkit(tmp_path, image_size=16)
    obs0 = tk.execute_tool("observe", {})
    ref0 = obs0.data["state"]["observation_refs"][0]["ref"]
    assert not tk.execute_tool("data_read", {"ref": ref0}).is_error

    # Consecutive observe() with no intervening acts is idempotent.
    obs0_repeat = tk.execute_tool("observe", {})
    assert obs0_repeat.data["state"]["observation_refs"][0]["ref"] == ref0
    assert not tk.execute_tool("data_read", {"ref": ref0}).is_error

    # After a physical move, both obs0 and obs1 refs work within the same cell.
    moved = tk.execute_tool("move_delta", {"dxyz": [0.02, 0.0, 0.0]})
    ref1 = moved.data["state"]["observation_refs"][0]["ref"]
    assert not tk.execute_tool("data_read", {"ref": ref0}).is_error
    assert not tk.execute_tool("data_read", {"ref": ref1}).is_error

    # Next turn observe() expires all previous-cell refs and mints fresh ones.
    obs1 = tk.execute_tool("observe", {})
    ref1_fresh = obs1.data["state"]["observation_refs"][0]["ref"]
    assert obs1.data["state"]["observation_id"] == moved.data["state"]["observation_id"]
    assert ref1_fresh != ref1
    assert tk.execute_tool("data_read", {"ref": ref0}).is_error
    assert tk.execute_tool("data_read", {"ref": ref1}).is_error
    assert not tk.execute_tool("data_read", {"ref": ref1_fresh}).is_error

    # Even a non-motion act (ground) rotates tokens on the next observe().
    obs_id = obs1.data["state"]["observation_id"]
    tk.execute_tool("ground", {"pixel_xy": [5, 2], "observation_id": obs_id})
    obs2 = tk.execute_tool("observe", {})
    ref2_fresh = obs2.data["state"]["observation_refs"][0]["ref"]
    assert ref2_fresh != ref1_fresh
    assert tk.execute_tool("data_read", {"ref": ref1_fresh}).is_error
    assert not tk.execute_tool("data_read", {"ref": ref2_fresh}).is_error


def test_backproject_rotated_extrinsic_and_dynamic_wrist_pose(tmp_path):
    # Non-identity rotated extrinsic_cam2world: verify world_xyz == R @ p_cam + t.
    depth = np.full((6, 8), 2.0, dtype=np.float64)
    k_mat = np.array(
        [[16.0, 0.0, 4.0], [0.0, 16.0, 3.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    rot = Rotation.from_euler("xyz", [0.4, -0.7, 1.1]).as_matrix()
    trans = np.array([0.3, -0.5, 0.8], dtype=np.float64)
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = rot
    extrinsic[:3, 3] = trans

    world_xyz = backproject_depth_to_world(depth, k_mat, extrinsic)
    col, row = 6, 1
    p_cam = np.array([(col - 4.0) * 2.0 / 16.0, (row - 3.0) * 2.0 / 16.0, 2.0])
    np.testing.assert_allclose(world_xyz[row, col], rot @ p_cam + trans, atol=1e-6)

    # Dynamic wrist extrinsic updates after motion.
    tk, env = _make_toolkit(tmp_path, image_size=16)
    state0 = tk.execute_tool("data_state", {}).data
    wrist_ref0 = next(
        r
        for r in state0["observation_refs"]
        if r["camera"] == "wrist" and r["kind"] == "world_from_camera"
    )
    wfc0 = decode_ndarray_wire(tk.execute_tool("data_read", {"ref": wrist_ref0}).data)
    g0 = tk.execute_tool(
        "ground",
        {
            "pixel_xy": [8, 8],
            "observation_id": state0["observation_id"],
            "camera": "wrist",
        },
    ).data["result"]

    moved = tk.execute_tool("move_delta", {"dxyz": [0.08, -0.05, 0.04]})
    assert moved.data["result"]["status"] == "completed"
    state1 = moved.data["state"]
    wrist_ref1 = next(
        r
        for r in state1["observation_refs"]
        if r["camera"] == "wrist" and r["kind"] == "world_from_camera"
    )
    wfc1 = decode_ndarray_wire(tk.execute_tool("data_read", {"ref": wrist_ref1}).data)
    np.testing.assert_allclose(
        wfc1[:3, 3] - wfc0[:3, 3], [0.08, -0.05, 0.04], atol=0.005
    )
    g1 = tk.execute_tool(
        "ground",
        {
            "pixel_xy": [8, 8],
            "observation_id": state1["observation_id"],
            "camera": "wrist",
        },
    ).data["result"]
    np.testing.assert_allclose(
        np.asarray(g1["world_xyz"]) - np.asarray(g0["world_xyz"]),
        [0.08, -0.05, 0.04],
        atol=0.005,
    )


def test_large_angle_quaternion_clipping_and_wrap_angle_boundary(tmp_path):
    assert wrap_angle(np.pi + 0.2) == pytest.approx(-np.pi + 0.2, abs=1e-6)
    assert wrap_angle(-np.pi - 0.2) == pytest.approx(np.pi - 0.2, abs=1e-6)

    tk, env = _make_toolkit(tmp_path, image_size=16)
    goal_rot = Rotation.from_rotvec([0.0, 1.4, 0.0]) * env.rot
    res = tk.execute_tool(
        "move_pose",
        {
            "quaternion_xyzw": goal_rot.as_quat().tolist(),
            "pitch_step": 0.08,
            "yaw_step": 0.04,
            "max_steps": 60,
        },
    )
    assert res.data["result"]["status"] == "completed"
    assert res.data["result"]["orientation_error_rad"]["geodesic"] < 0.05
    # First action must be clipped to min(pitch_step, yaw_step)=0.04 divided by 0.10 -> norm 0.40.
    first_rot_norm = float(np.linalg.norm(env.actions[0][3:6]))
    assert first_rot_norm == pytest.approx(0.4, abs=1e-4)

    # Yaw wrap across +/-pi: start near +3.0 rad, command -3.0 rad -> takes short positive path.
    env.actions.clear()
    env.rot = Rotation.from_euler("z", 3.0) * Rotation.from_euler("x", np.pi)
    res_wrap = tk.execute_tool(
        "move_pose",
        {"target_yaw": -3.0, "yaw_step": 0.08, "max_steps": 20},
    )
    assert res_wrap.data["result"]["status"] == "completed"
    assert len(env.actions) <= 6
    assert env.actions[0][5] > 0.0


def test_move_to_uses_cached_eef_pos_in_loop(tmp_path):
    class CountingEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.raw_obs_calls = 0

        def raw_obs(self) -> dict[str, Any]:
            self.raw_obs_calls += 1
            return super().raw_obs()

    env = CountingEnv(image_size=16)
    tk, _ = _make_toolkit(tmp_path, env=env, image_size=16)
    calls_before = env.raw_obs_calls
    res = tk.execute_tool("move_pose", {"xyz": [0.25, 0.0, 0.40], "max_steps": 40})
    assert res.data["result"]["status"] == "completed"
    steps_used = res.data["result"]["execution"]["steps_used"]
    assert steps_used >= 9
    # Expect initial + final raw_obs inside move_to_xr3 plus 1 in boundary capture (not 1 per step).
    assert env.raw_obs_calls - calls_before <= 4


def test_execute_tool_scheduler_pause_close_and_concurrent_invalid_args(tmp_path):
    # 1. Paused / closed scheduler rejects invalid args as tool_cancelled without calling check_success.
    check_calls = 0

    class TrackingEnv(FakeLiberoEnv):
        def check_success(self) -> bool:
            nonlocal check_calls
            check_calls += 1
            return super().check_success()

    tk, _ = _make_toolkit(
        tmp_path / "pause", env=TrackingEnv(image_size=16), image_size=16
    )
    tk.cancel_active_and_wait()
    before_checks = check_calls
    paused_bad = tk.execute_tool("move_pose", {"max_steps": "not_an_int"})
    assert paused_bad.data["code"] == "tool_cancelled"
    assert paused_bad.data["interrupted"] is True
    assert check_calls == before_checks
    tk.resume_calls()

    tk.close()
    closed_bad = tk.execute_tool("move_pose", {"max_steps": "not_an_int"})
    assert closed_bad.data["code"] == "tool_cancelled"
    assert closed_bad.data["interrupted"] is True
    assert check_calls == before_checks

    # 2. Concurrent invalid-arg call serializes behind an active exclusive motion.
    entered_step = threading.Event()
    release_step = threading.Event()

    class BlockingEnv(FakeLiberoEnv):
        def step(self, action: np.ndarray):
            entered_step.set()
            assert release_step.wait(timeout=5.0)
            return super().step(action)

    tk2, _ = _make_toolkit(
        tmp_path / "concurrent", env=BlockingEnv(image_size=16), image_size=16
    )
    obs0 = tk2.execute_tool("data_state", {}).data["observation_id"]
    move_out: dict[str, Any] = {}
    bad_out: dict[str, Any] = {}

    t_move = threading.Thread(
        target=lambda: move_out.setdefault(
            "res", tk2.execute_tool("set_gripper", {"gripper": 1.0, "steps": 1})
        )
    )
    t_move.start()
    assert entered_step.wait(timeout=5.0)

    t_bad = threading.Thread(
        target=lambda: bad_out.setdefault(
            "res", tk2.execute_tool("move_pose", {"max_steps": 9999})
        )
    )
    t_bad.start()
    # Give t_bad a moment to reach the scheduler wait; it must not finish while move is blocked.
    t_bad.join(timeout=0.1)
    assert t_bad.is_alive()

    release_step.set()
    t_move.join(timeout=5.0)
    t_bad.join(timeout=5.0)
    assert not t_move.is_alive() and not t_bad.is_alive()
    assert bad_out["res"].data["result"]["status"] == "argument_error"
    assert bad_out["res"].data["state"]["observation_id"] != obs0
    assert (
        bad_out["res"].data["state"]["observation_id"]
        == move_out["res"].data["state"]["observation_id"]
    )


def test_mid_motion_tool_cancelled_tracks_steps_and_handles_capture_failure(
    tmp_path, monkeypatch
):
    # Case A: Cancel after 3 steps -> control_steps == 3 and fresh obs reflects 3 steps.
    step_three = threading.Event()
    proceed_four = threading.Event()

    class CancelAfterThreeEnv(FakeLiberoEnv):
        def step(self, action: np.ndarray):
            res = super().step(action)
            if len(self.actions) == 3:
                step_three.set()
                assert proceed_four.wait(timeout=5.0)
            return res

    tk, env = _make_toolkit(
        tmp_path / "cancel3", env=CancelAfterThreeEnv(image_size=16), image_size=16
    )
    out: dict[str, Any] = {}
    t = threading.Thread(
        target=lambda: out.setdefault(
            "res",
            tk.execute_tool("move_pose", {"xyz": [0.25, 0.0, 0.40], "max_steps": 40}),
        )
    )
    t.start()
    assert step_three.wait(timeout=5.0)
    cancel_thread = threading.Thread(target=tk.cancel_active_and_wait)
    cancel_thread.start()
    # Wait until scheduler marks active call cancelled, then let step 3 return so step 4 checks cancel.
    with tk._scheduler.condition:
        tk._scheduler.condition.wait_for(lambda: tk._scheduler.paused, timeout=5.0)
    proceed_four.set()
    t.join(timeout=5.0)
    cancel_thread.join(timeout=5.0)
    assert out["res"].data["code"] == "tool_cancelled"
    assert len(env.actions) == 3
    tk.resume_calls()
    state = tk.execute_tool("data_state", {}).data
    assert state["robot"]["control_steps"] == 3

    # Case B: Cancel when post-motion render fails -> ToolCancelled is NOT masked.
    step_one = threading.Event()
    proceed_two = threading.Event()

    class CancelRenderFailEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.fail_render = False

        def step(self, action: np.ndarray):
            res = super().step(action)
            if len(self.actions) == 1:
                self.fail_render = True
                step_one.set()
                assert proceed_two.wait(timeout=5.0)
            return res

        def render_camera(self, *args: Any, **kwargs: Any):
            if self.fail_render:
                raise RuntimeError("egl context lost")
            return super().render_camera(*args, **kwargs)

    tk_fail, _ = _make_toolkit(
        tmp_path / "cancel_fail", env=CancelRenderFailEnv(image_size=16), image_size=16
    )
    out_fail: dict[str, Any] = {}
    t2 = threading.Thread(
        target=lambda: out_fail.setdefault(
            "res", tk_fail.execute_tool("set_gripper", {"gripper": 1.0, "steps": 5})
        )
    )
    t2.start()
    assert step_one.wait(timeout=5.0)
    c2 = threading.Thread(target=tk_fail.cancel_active_and_wait)
    c2.start()
    with tk_fail._scheduler.condition:
        tk_fail._scheduler.condition.wait_for(
            lambda: tk_fail._scheduler.paused, timeout=5.0
        )
    proceed_two.set()
    t2.join(timeout=5.0)
    c2.join(timeout=5.0)
    assert out_fail["res"].data["code"] == "tool_cancelled"

    # Case C: close() during motion skips post-motion capture render.
    step_close = threading.Event()
    proceed_close = threading.Event()

    class CloseDuringStepEnv(FakeLiberoEnv):
        def step(self, action: np.ndarray):
            res = super().step(action)
            if len(self.actions) == 1:
                step_close.set()
                assert proceed_close.wait(timeout=5.0)
            return res

    tk_close, env_close = _make_toolkit(
        tmp_path / "close_mid", env=CloseDuringStepEnv(image_size=16), image_size=16
    )
    # Keep the close/motion race independent of starting an external video encoder.
    save = Mock()
    monkeypatch.setattr(tk_close._state, "save", save)
    renders_before_move = len(env_close.render_calls)
    out_close: dict[str, Any] = {}
    t3 = threading.Thread(
        target=lambda: out_close.setdefault(
            "res", tk_close.execute_tool("set_gripper", {"gripper": 1.0, "steps": 5})
        )
    )
    t3.start()
    assert step_close.wait(timeout=5.0)
    close_thread = threading.Thread(target=tk_close.close)
    close_thread.start()
    with tk_close._scheduler.condition:
        tk_close._scheduler.condition.wait_for(
            lambda: tk_close._scheduler.closed, timeout=5.0
        )
    proceed_close.set()
    t3.join(timeout=5.0)
    close_thread.join(timeout=5.0)
    assert not close_thread.is_alive()
    save.assert_called_once()
    assert out_close["res"].data["code"] == "tool_cancelled"
    assert len(env_close.render_calls) == renders_before_move

    # Case D: Non-cancelled capture failure returns structured infrastructure_error
    # and fails closed with _finish=True / stop_reason="execution_state_unknown".
    class PostRenderErrorEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.fail_next = False

        def render_camera(self, *args: Any, **kwargs: Any):
            if self.fail_next:
                raise RuntimeError("transient renderer error")
            return super().render_camera(*args, **kwargs)

    tk_infra, env_infra = _make_toolkit(
        tmp_path / "infra", env=PostRenderErrorEnv(image_size=16), image_size=16
    )
    env_infra.fail_next = True
    infra_res = tk_infra.execute_tool("set_gripper", {"gripper": 1.0, "steps": 1})
    assert not infra_res.is_error
    assert infra_res.data["result"]["status"] == "infrastructure_error"
    assert "transient renderer error" in infra_res.data["result"]["error"]
    assert infra_res.data["_finish"] is True
    assert infra_res.data["stop_reason"] == "execution_state_unknown"
    assert infra_res.data["status"] == "failure"

    # Subsequent calls are blocked once physical state is unknown.
    env_infra.fail_next = False
    blocked_after = tk_infra.execute_tool("move_delta", {"dxyz": [0.01, 0.0, 0.0]})
    assert blocked_after.data["result"]["status"] == "infrastructure_error"
    assert blocked_after.data["result"]["motion_attempted"] is False
    assert blocked_after.data["_finish"] is True
    assert blocked_after.data["stop_reason"] == "execution_state_unknown"


def test_infrastructure_error_fail_closed_for_motion_and_molmo_rpc(tmp_path):
    """P0-5: post-motion capture failure, motion RPC error, and Molmo RPC error all fail-close."""

    # 1a. Mid-motion RPC error + broken render & check_success still returns structured fail-closed receipt.
    class BrokenMotionEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.fail_on_step = False
            self.dead = False

        def step(self, action: np.ndarray):
            if self.fail_on_step:
                self.dead = True
                raise ConnectionError("env_server disconnected mid-motion")
            return super().step(action)

        def render_camera(self, *args: Any, **kwargs: Any):
            if self.dead:
                raise ConnectionError("env_server disconnected on render")
            return super().render_camera(*args, **kwargs)

        def check_success(self) -> bool:
            if self.dead:
                raise ConnectionError("env_server disconnected on check_success")
            return super().check_success()

    tk_m, env_m = _make_toolkit(
        tmp_path / "motion_rpc", env=BrokenMotionEnv(image_size=16), image_size=16
    )
    env_m.fail_on_step = True
    m_res = tk_m.execute_tool("move_pose", {"xyz": [0.05, 0.0, 0.40]})
    assert not m_res.is_error
    assert m_res.data["result"]["status"] == "infrastructure_error"
    assert m_res.data["result"]["motion_attempted"] is True
    assert "ConnectionError" in m_res.data["result"]["execution_error"]
    assert "post-motion observation capture failed" in m_res.data["result"]["error"]
    assert m_res.data["_finish"] is True
    assert m_res.data["stop_reason"] == "execution_state_unknown"

    # 1b. Pre-motion check_success RPC error fails closed cleanly with motion_attempted=False.
    tk_pre, env_pre = _make_toolkit(
        tmp_path / "pre_motion_rpc", env=BrokenMotionEnv(image_size=16), image_size=16
    )
    env_pre.dead = True
    pre_res = tk_pre.execute_tool("move_pose", {"xyz": [0.05, 0.0, 0.40]})
    assert not pre_res.is_error
    assert pre_res.data["result"]["status"] == "infrastructure_error"
    assert pre_res.data["result"]["motion_attempted"] is False
    assert "ConnectionError" in pre_res.data["result"]["error"]
    assert pre_res.data["_finish"] is True
    assert pre_res.data["stop_reason"] == "execution_state_unknown"

    # 2. Molmo RPC exception in ground() and move_pose(target=...) fails closed cleanly.
    class BrokenMolmo:
        def ground_surface(self, image: Any, query: str) -> MolmoResult:
            del image, query
            raise ConnectionError("molmo server unreachable")

    tk_g, _ = _make_toolkit(
        tmp_path / "molmo_ground",
        pointing_mode="molmo",
        molmo_client=BrokenMolmo(),
        image_size=16,
    )
    g_res = tk_g.execute_tool("ground", {"query": "red mug", "camera": "agentview"})
    assert not g_res.is_error
    assert g_res.data["result"]["status"] == "infrastructure_error"
    assert g_res.data["result"]["motion_attempted"] is False
    assert "ConnectionError: molmo server unreachable" in g_res.data["result"]["error"]
    assert g_res.data["_finish"] is True
    assert g_res.data["stop_reason"] == "execution_state_unknown"

    tk_mp, env_mp = _make_toolkit(
        tmp_path / "molmo_move_pose",
        pointing_mode="molmo",
        molmo_client=BrokenMolmo(),
        image_size=16,
    )
    mp_res = tk_mp.execute_tool(
        "move_pose",
        {
            "target": {
                "query": "red mug",
                "camera": "agentview",
                "offset_xyz": [0, 0, 0.05],
            }
        },
    )
    assert not mp_res.is_error
    assert mp_res.data["result"]["status"] == "infrastructure_error"
    assert mp_res.data["result"]["motion_attempted"] is False
    assert "ConnectionError: molmo server unreachable" in mp_res.data["result"]["error"]
    assert mp_res.data["_finish"] is True
    assert mp_res.data["stop_reason"] == "execution_state_unknown"
    assert env_mp.actions == []

    # 3. Direct sequential calls after execution_state_unknown never touch the env across all 5 primitives.
    class FailAfterFirstStepEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.fail_render = False
            self.fail_check_success = False

        def render_camera(self, *args: Any, **kwargs: Any):
            if self.fail_render:
                self.fail_check_success = True
                raise RuntimeError("renderer crashed after grip")
            return super().render_camera(*args, **kwargs)

        def check_success(self) -> bool:
            if self.fail_check_success:
                raise ConnectionError("env_server dead on check_success")
            return super().check_success()

    tk_seq, env_seq = _make_toolkit(
        tmp_path / "seq_abort", env=FailAfterFirstStepEnv(image_size=16), image_size=16
    )
    env_seq.fail_render = True
    first_res = tk_seq.execute_tool("set_gripper", {"gripper": 1, "steps": 1})
    assert first_res.data["result"]["status"] == "infrastructure_error"
    assert first_res.data["_finish"] is True
    assert first_res.data["stop_reason"] == "execution_state_unknown"
    assert first_res.data["status"] == "failure"
    assert len(env_seq.actions) == 1

    # Every subsequent primitive call fails closed with zero additional env steps.
    for tool_name, tool_args in (
        ("move_delta", {"dxyz": [0.05, 0.0, 0.0]}),
        ("move_pose", {"xyz": [0.05, 0.0, 0.40]}),
        ("set_gripper", {"gripper": -1, "steps": 2}),
        (
            "ground",
            {
                "camera": "agentview",
                "pixel_xy": [8, 8],
                "observation_id": first_res.data["state"]["observation_id"],
            },
        ),
        ("finish", {"status": "stuck", "summary": "done"}),
    ):
        followup = tk_seq.execute_tool(tool_name, tool_args)
        assert not followup.is_error, f"{tool_name} raised error instead of fail-close"
        assert followup.data["result"]["status"] == "infrastructure_error"
        assert followup.data["result"]["motion_attempted"] is False
        assert followup.data["_finish"] is True
        assert followup.data["stop_reason"] == "execution_state_unknown"
        assert followup.data["status"] == "failure"
    assert len(env_seq.actions) == 1

    # Read-only cached state inspection still succeeds without hitting dead env.check_success().
    ds = tk_seq.execute_tool("data_state", {})
    assert not ds.is_error
    assert ds.data["observation_id"] == first_res.data["state"]["observation_id"]


def test_max_steps_upper_bound_rejected_upfront_without_rendering(tmp_path):
    tk, env = _make_toolkit(tmp_path, image_size=16)
    renders_before = len(env.render_calls)

    bad_pose = tk.execute_tool(
        "move_pose", {"xyz": [0.05, 0.0, 0.40], "max_steps": 2000}
    )
    assert bad_pose.data["result"]["status"] == "argument_error"
    assert bad_pose.data["result"]["motion_attempted"] is False
    assert len(env.render_calls) == renders_before
    assert env.actions == []

    bad_delta = tk.execute_tool(
        "move_delta", {"dxyz": [0.01, 0.0, 0.0], "max_steps": 2000}
    )
    assert bad_delta.data["result"]["status"] == "argument_error"
    assert bad_delta.data["result"]["motion_attempted"] is False
    assert len(env.render_calls) == renders_before
    assert env.actions == []


def test_native_success_error_propagates_and_terminal_without_success_is_failure(
    tmp_path,
):
    class BrokenSuccessEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.raise_on_check = False

        def check_success(self) -> bool:
            if self.raise_on_check:
                raise RuntimeError("check_success rpc failure")
            return super().check_success()

    tk_err, env_err = _make_toolkit(
        tmp_path / "err", env=BrokenSuccessEnv(image_size=16), image_size=16
    )
    env_err.raise_on_check = True
    with pytest.raises(RuntimeError, match="check_success rpc failure"):
        tk_err.solved()

    class TerminatedWithoutSuccessEnv(FakeLiberoEnv):
        def step(self, action: np.ndarray):
            obs, _, _, trunc, info = super().step(action)
            self.terminated = True
            self.native_success = False
            return obs, 0.0, True, trunc, info

    tk_term, _ = _make_toolkit(
        tmp_path / "term_fail",
        env=TerminatedWithoutSuccessEnv(image_size=16),
        image_size=16,
    )
    res = tk_term.execute_tool("set_gripper", {"gripper": 1.0, "steps": 1})
    assert res.data["_finish"] is True
    assert res.data["stop_reason"] == "environment_terminal"
    assert res.data["status"] == "failure"


def test_observation_refs_raises_when_retention_limit_exceeded(tmp_path):
    tk, _ = _make_toolkit(tmp_path, image_size=16)
    obs1 = tk._observations.get()
    # Compute exact byte size of one observation's arrays.
    probe = ObservationRefs(max_bytes=1024 * 1024)
    probe.capture(obs1)
    one_obs_bytes = probe.size

    refs = ObservationRefs(max_bytes=one_obs_bytes + 10)
    rows1 = refs.capture(obs1)
    token1 = rows1[0]["ref"]
    assert refs.read_array(token1) is not None

    obs2 = tk._observations.capture(control_steps=1)
    with pytest.raises(RuntimeError, match="observation retention limit reached"):
        refs.capture(obs2)
    # Existing references were NOT evicted.
    assert refs.read_array(token1) is not None


# ---------------------------------------------------------------------------
# 7. Molmo mode contract
# ---------------------------------------------------------------------------


def test_molmo_pointing_mode_blocks_direct_xyz_and_grounds_query(tmp_path):
    class FakeMolmo:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def ground(self, image: np.ndarray, query: str) -> MolmoResult:
            self.queries.append(query)
            h, w = image.shape[:2]
            return MolmoResult(found=True, point_xy=(5.0, 2.0), image_size=(w, h))

    molmo = FakeMolmo()
    tk, _ = _make_toolkit(
        tmp_path, pointing_mode="molmo", molmo_client=molmo, image_size=16
    )
    move_schema = {t.name: t.input_schema for t in tk.list_tools()}["move_pose"]
    assert "xyz" not in move_schema["properties"]

    # Direct xyz rejected as argument_error.
    blocked = tk.execute_tool("move_pose", {"xyz": [0.1, 0.0, 0.4]})
    assert blocked.data["result"]["status"] == "argument_error"
    assert "direct xyz is disabled" in blocked.data["result"]["error"]

    # ground(query=...) succeeds and records measurement (XR3 MolmoGrounding omits pointing_source).
    g = tk.execute_tool("ground", {"query": "red mug rim", "camera": "agentview"})
    assert g.data["result"]["status"] == "completed"
    assert g.data["result"]["pixel_xy"] == [5, 2]
    assert "pointing_source" not in g.data["result"]
    assert "pointing_source" not in g.data["state"]["measurements"][-1]
    assert molmo.queries[0] == "red mug rim"


def test_molmo_surface_grounding_end_to_end_loopback(tmp_path):
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    requests_seen: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = [
        {"found": True, "point_xy": [8.0, 8.0], "image_size": [16, 16]},
        {"found": True, "point_xy": [8.0, 8.0], "image_size": [16, 16]},
        {"found": False, "point_xy": None, "image_size": [16, 16]},
    ]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_seen.append(req)
            body = json.dumps({"result": responses.pop(0)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        client = MolmoClient(
            RoleRpcTransport(url, prefer_msgpack=False, allow_shm=False),
            point_mode="surface",
        )
        try:
            tk, _ = _make_toolkit(
                tmp_path, pointing_mode="molmo", molmo_client=client, image_size=16
            )

            # 1. ground() delegates to grounder.ground with mode="surface".
            g = tk.execute_tool(
                "ground", {"query": "red mug rim", "camera": "agentview"}
            )
            assert g.data["result"]["status"] == "completed"
            assert g.data["result"]["found"] is True
            assert g.data["result"]["pixel_xy"] == [8, 8]
            assert requests_seen[0]["method"] == "grounder.ground"
            assert requests_seen[0]["kwargs"]["mode"] == "surface"

            # 2. move_pose(target={query, offset_xyz}) grounds and executes motion.
            mv = tk.execute_tool(
                "move_pose",
                {
                    "target": {
                        "query": "red mug rim",
                        "camera": "agentview",
                        "offset_xyz": [0.0, 0.0, -1.0],
                    },
                    "gripper": "hold",
                },
            )
            assert mv.data["result"]["status"] == "completed"
            assert mv.data["result"]["grounding"]["found"] is True
            np.testing.assert_allclose(
                mv.data["result"]["execution"]["final_eef_pos"],
                [0.2, -0.1, 0.5],
                atol=0.012,
            )

            # 3. Miss response -> localization_failed.
            bad = tk.execute_tool(
                "ground", {"query": "two mugs", "camera": "agentview"}
            )
            assert bad.data["result"]["status"] == "localization_failed"
            assert bad.data["result"]["found"] is False
        finally:
            client.grounder.transport.close()
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 8. XR3 LIBERO code_system prompt
# ---------------------------------------------------------------------------


def test_lento_code_system_prompt_sections_and_explanation_toggle():
    sections = code_system_prompt(
        {
            "pointing_mode": "pixel",
            "task_language": "pick up the bowl",
            "code_explanation": False,
        }
    )
    assert set(sections) == {
        "GENERAL",
        "NATIVE_MOTION_DETAILS",
        "SEMANTIC_MAP",
        "CAPABILITIES",
        "TASK",
    }
    rendered = format_prompt(sections, variables={})
    assert "pixel_xy=[column,row]" in rendered
    assert "world_from_camera" in rendered
    assert (
        "Semantic map disabled: no object-map memory or map relations are available."
        in rendered
    )
    assert "The model-visible semantic_map is a compact JSON table:" in rendered
    assert (
        "Enabled ACT primitives: finish, ground, move_delta, move_pose, set_gripper"
        in rendered
    )
    assert "pick up the bowl" in rendered
    assert "explanation keyword argument" not in rendered
    # Must NOT duplicate robot-agnostic single-cell / stdout / budget sections.
    assert "Persistence and task budget" not in rendered
    assert "DONE sentinel" not in rendered

    with_expl_sections = code_system_prompt(
        {
            "pointing_mode": "pixel",
            "task": 0,  # int task index must NOT leak into TASK section
            "code_explanation": True,
        }
    )
    assert "TASK" not in with_expl_sections
    from robots.libero.lento.prompts import TEACHER_EXPLANATION

    assert TEACHER_EXPLANATION in with_expl_sections["GENERAL"]
    # Contract with core PromptBundle deduplication: single robot-owned explanation
    # block inside GENERAL using the XR3 verbatim "explanation keyword argument" text.
    with_expl = format_prompt(with_expl_sections, variables={})
    assert with_expl.lower().replace("`", "").count("explanation keyword argument") == 1
    assert "Action explanation" not in with_expl


def test_xr3_data_state_and_finish_contracts_match_xr3_wording(tmp_path: Path):
    tk, _ = _make_toolkit(tmp_path, pointing_mode="pixel")
    tools = {t.name: t for t in tk.list_tools()}
    data_state_desc = tools["data_state"].description
    assert (
        "gripper_qpos_m finger joint positions in meters, not opening width"
        in data_state_desc
    )
    assert "progress_fields:" in data_state_desc
    assert "observation_refs:" in data_state_desc
    assert "measurements:" in data_state_desc
    assert (
        "Return a NumPy copy of an advertised observation array."
        in tools["data_read"].description
    )
    finish_status_desc = tools["finish"].input_schema["properties"]["status"][
        "description"
    ]
    assert (
        "stuck is reserved for explicitly exhausted task budget" in finish_status_desc
    )


def test_xr3_stateless_prompt_parity_across_transports_and_roles(tmp_path: Path):
    import json

    from robots.libero import robot_spec
    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.prompt.stateless_code import (
        QWEN_PYTHON_FORMAT,
        adapt_stateless_system_prompt,
        stateless_code_api_reference,
    )
    from rpent.stateless.contracts import StatelessLimits

    class _DummyMolmo:
        def point(self, *args, **kwargs):
            return {"found": False}

    tk_molmo, _ = _make_toolkit(
        tmp_path / "molmo",
        pointing_mode="molmo",
        molmo_client=_DummyMolmo(),
        image_size=16,
    )
    policy_molmo = CodePolicyTools(
        tk_molmo,
        output_dir=tmp_path / "molmo_policy",
        timeout_s=600.0,
        max_calls=32,
        include_images=True,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
        finish_any_tool=True,
    )
    spec = robot_spec.get_robot_spec()
    limits_dict = StatelessLimits(
        timeout_s=600.0, max_act_calls=32, max_cells=120
    ).to_dict()
    limits_compact = json.dumps(limits_dict, ensure_ascii=False, separators=(",", ":"))
    try:
        robot_tools = policy_molmo.robot_tools()
        data_tools = policy_molmo.data_tools()
        md_fallback = stateless_code_api_reference(
            robot_tools, data_tools, data_prefix="data_"
        )

        # 1. Codex teacher (Astra, Molmo, semantic map ON).
        raw_teacher = spec.prompts.render(
            "system",
            variables={
                "policy_mode": "code",
                "planner": "stateless",
                "code_api": "lento",
                "pointing_mode": "molmo",
                "semantic_map_enabled": True,
                "code_explanation": True,
                "task_language": "put both the alphabet soup and the tomato sauce in the basket",
                "code_policy_api": md_fallback,
                "execution_limits": json.dumps(limits_dict, ensure_ascii=False),
                "_stateless_robot_tools": robot_tools,
                "_stateless_data_tools": data_tools,
                "_stateless_data_prefix": "data_",
                "_stateless_limits": limits_dict,
            },
        )
        codex_prompt = adapt_stateless_system_prompt(
            raw_teacher, transport="codex", model="gpt-6-astra"
        )
        assert codex_prompt.startswith(
            "Use agentview as the primary visual reference for motion direction."
        )
        assert "world_from_camera" in codex_prompt.splitlines()[0]
        assert "tools.mcp__rpent__python(code=...)" in codex_prompt
        assert "═══" not in codex_prompt
        markers = [
            "Use agentview as the primary visual reference",
            "Use the registered tools.mcp__rpent__python(code=...) tool",
            "robo exposes only the methods in the API reference.",
            "Persistence and task budget:",
            "Full three-axis rotation is available through the same Python methods:",
            "Full-feedback history is stored once:",
            "The model-facing full_feedback.history_first.v1 text groups each prior cell and its ACT receipts before CURRENT_CONTEXT",
            "\nGENERAL\n",
            "\nNATIVE_MOTION_DETAILS\n",
            "\nHISTORY\nstep_feedback contains retained ACT attempts",
            "\nSEMANTIC_MAP\nSemantic map enabled:",
            "\nCAPABILITIES\nEnabled ACT primitives: finish, ground, move_delta, move_pose, set_gripper",
            "\nTASK: put both the alphabet soup and the tomato sauce in the basket",
            "\nAPI REFERENCE: {",
            f"\nEXECUTION LIMITS: {limits_compact}",
        ]
        positions = [codex_prompt.index(m) for m in markers]
        assert positions == sorted(positions)
        # Camera world_from_camera appears only in the leading paragraph, not duplicated in NATIVE_MOTION_DETAILS.
        assert codex_prompt.count("world_from_camera via data.read()") == 1
        api_teacher_str = codex_prompt.split("\nAPI REFERENCE: ", 1)[1].split(
            "\nEXECUTION LIMITS: ", 1
        )[0]
        parsed_api = json.loads(api_teacher_str)
        assert "Surface" in parsed_api["$defs"]
        assert "xyz" not in parsed_api["methods"]["move_pose"]["properties"]
        assert all(
            "explanation" in m["properties"] for m in parsed_api["methods"].values()
        )
        assert isinstance(parsed_api["data"]["state()"], dict)
        assert "robot.contact" in parsed_api["data"]["state()"]
        assert isinstance(parsed_api["data"]["read(ref)"], str)

        # 2. Chat-completions student (Qwen3.8-27B, explanation OFF, Qwen suffix ON).
        raw_student = spec.prompts.render(
            "system",
            variables={
                "policy_mode": "code",
                "planner": "stateless",
                "code_api": "lento",
                "pointing_mode": "molmo",
                "semantic_map_enabled": True,
                "code_explanation": False,
                "task_language": "put both the alphabet soup and the tomato sauce in the basket",
                "code_policy_api": md_fallback,
                "execution_limits": json.dumps(limits_dict, ensure_ascii=False),
                "_stateless_robot_tools": robot_tools,
                "_stateless_data_tools": data_tools,
                "_stateless_data_prefix": "data_",
                "_stateless_limits": limits_dict,
            },
        )
        qwen_prompt = adapt_stateless_system_prompt(
            raw_student, transport="api", model="Qwen3.8-27B"
        )
        assert "Use the registered python(code=...) tool" in qwen_prompt
        assert "tools.mcp__rpent__python(code=...)" not in qwen_prompt
        assert "explanation keyword argument" not in qwen_prompt
        api_student_str = qwen_prompt.split("\nAPI REFERENCE: ", 1)[1].split(
            "\nEXECUTION LIMITS: ", 1
        )[0]
        parsed_student = json.loads(api_student_str)
        assert all(
            "explanation" not in m["properties"]
            for m in parsed_student["methods"].values()
        )
        assert qwen_prompt.endswith(QWEN_PYTHON_FORMAT)
    finally:
        policy_molmo.close()

    # 3. Pixel pointing mode with semantic map OFF.
    tk_pixel, _ = _make_toolkit(
        tmp_path / "pixel", pointing_mode="pixel", image_size=16
    )
    policy_pixel = CodePolicyTools(
        tk_pixel,
        output_dir=tmp_path / "pixel_policy",
        timeout_s=600.0,
        max_calls=32,
        include_images=True,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
        finish_any_tool=True,
    )
    try:
        raw_pixel = spec.prompts.render(
            "system",
            variables={
                "policy_mode": "code",
                "planner": "stateless",
                "code_api": "lento",
                "pointing_mode": "pixel",
                "semantic_map_enabled": False,
                "code_explanation": True,
                "task_language": "open the middle drawer",
                "_stateless_robot_tools": policy_pixel.robot_tools(),
                "_stateless_data_tools": policy_pixel.data_tools(),
                "_stateless_data_prefix": "data_",
                "_stateless_limits": limits_dict,
            },
        )
        api_pixel_str = raw_pixel.split("\nAPI REFERENCE: ", 1)[1].split(
            "\nEXECUTION LIMITS: ", 1
        )[0]
        parsed_pixel = json.loads(api_pixel_str)
        assert "PixelSurface" in parsed_pixel["$defs"]
        assert "xyz" in parsed_pixel["methods"]["move_pose"]["properties"]
        assert set(parsed_pixel["methods"]["ground"]["required"]) == {
            "pixel_xy",
            "observation_id",
        }
        assert "Semantic map disabled:" in raw_pixel
    finally:
        policy_pixel.close()


def test_lento_non_stateless_planner_keeps_c59aa38_tool_descriptions_and_schemas(
    tmp_path: Path,
):
    """Non-stateless planners (--planner api --policy-mode code --code-api lento) keep shared tool docs intact."""
    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.prompt.code_policy import code_policy_api_reference

    class _DummyMolmo:
        def point(self, *args, **kwargs):
            return {"found": False}

    tk_pixel, _ = _make_toolkit(
        tmp_path / "non_stateless_pixel", pointing_mode="pixel", image_size=16
    )
    policy_pixel = CodePolicyTools(
        tk_pixel,
        output_dir=tmp_path / "non_stateless_pixel_policy",
        timeout_s=120.0,
        max_calls=32,
        include_images=True,
    )
    try:
        pixel_api = code_policy_api_reference(policy_pixel.robot_tools())
        assert "Back-project a selected [column, row] pixel" in pixel_api
        assert "norm <= 0.30 m" in pixel_api
        assert "Request task completion." in pixel_api
        assert "PixelTarget" in pixel_api
        assert (
            "Step budget (default 80 position-only, 150 with orientation)." in pixel_api
        )
    finally:
        policy_pixel.close()

    tk_molmo, _ = _make_toolkit(
        tmp_path / "non_stateless_molmo",
        pointing_mode="molmo",
        molmo_client=_DummyMolmo(),
        image_size=16,
    )
    policy_molmo = CodePolicyTools(
        tk_molmo,
        output_dir=tmp_path / "non_stateless_molmo_policy",
        timeout_s=120.0,
        max_calls=32,
        include_images=True,
    )
    try:
        molmo_api = code_policy_api_reference(policy_molmo.robot_tools())
        assert "Locate one visible surface point matching ``query``" in molmo_api
        assert "norm <= 0.30 m" in molmo_api
        assert "MolmoTarget" in molmo_api
        assert "Request task completion." in molmo_api
    finally:
        policy_molmo.close()


# ---------------------------------------------------------------------------
# 9. Slice 04 review fixes: post-action fail-close & finite / gripper validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        ("move_pose", {"xyz": [0.05, 0.0, 0.40]}),
        ("move_delta", {"dxyz": [0.04, 0.0, 0.0]}),
        ("move_delta", {"dxyz": [0.02, 0.0, 0.0], "delta_yaw": 0.1}),
        ("set_gripper", {"gripper": 1.0, "steps": 2}),
    ],
)
def test_post_action_check_success_failure_fails_closed_preserving_motion_evidence(
    tmp_path: Path, tool_name: str, tool_args: dict[str, Any]
):
    """If post-motion state/terminal queries fail after stepping, fail-close with motion_attempted=True."""

    class PostStepBrokenCheckEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.fail_check_after_step = False

        def step(self, action: np.ndarray):
            res = super().step(action)
            self.fail_check_after_step = True
            return res

        def check_success(self) -> bool:
            if self.fail_check_after_step:
                raise ConnectionError("env_server dropped during post-motion check")
            return super().check_success()

    tk, env = _make_toolkit(
        tmp_path, env=PostStepBrokenCheckEnv(image_size=16), image_size=16
    )
    obs0 = tk.execute_tool("data_state", {}).data["observation_id"]

    res = tk.execute_tool(tool_name, tool_args)
    assert not res.is_error
    assert len(env.actions) > 0
    r = res.data["result"]
    assert r["status"] == "infrastructure_error"
    assert r["motion_attempted"] is True
    assert "post-motion state/terminal query failed" in r["error"]
    assert "ConnectionError" in r["error"]
    assert "execution" in r
    assert r["observation_id"] is not None
    assert r["observation_id"] != obs0
    assert res.data["_finish"] is True
    assert res.data["stop_reason"] == "execution_state_unknown"
    assert res.data["status"] == "failure"

    # Sticky execution_state_unknown blocks follow-up motion without stepping env.
    actions_after = len(env.actions)
    followup = tk.execute_tool("set_gripper", {"gripper": -1.0, "steps": 1})
    assert followup.data["result"]["status"] == "infrastructure_error"
    assert followup.data["result"]["motion_attempted"] is False
    assert followup.data["_finish"] is True
    assert followup.data["stop_reason"] == "execution_state_unknown"
    assert len(env.actions) == actions_after


def test_post_action_snapshot_error_and_readonly_boundaries_fail_closed(tmp_path: Path):
    """Observation-ref / check_success failures in post-motion, ground, and finish fail closed."""
    # 1. Retention-limit / snapshot failure after motion still preserves motion_attempted=True.
    tk_snap, env_snap = _make_toolkit(tmp_path / "snap", image_size=16)

    def _boom_capture(_obs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("observation retention limit reached")

    tk_snap._refs.capture = _boom_capture  # type: ignore[method-assign]
    res_snap = tk_snap.execute_tool("set_gripper", {"gripper": 1.0, "steps": 2})
    assert not res_snap.is_error
    assert len(env_snap.actions) == 2
    assert res_snap.data["result"]["status"] == "infrastructure_error"
    assert res_snap.data["result"]["motion_attempted"] is True
    assert "observation retention limit reached" in res_snap.data["result"]["error"]
    assert res_snap.data["_finish"] is True
    assert res_snap.data["stop_reason"] == "execution_state_unknown"
    assert res_snap.data["state"]["observation_id"] is not None

    # 2. ground() (pixel & molmo) fails closed on snapshot failure and finish() on env check_success failure.
    class BrokenCheckEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.fail_check = False

        def check_success(self) -> bool:
            if self.fail_check:
                raise ConnectionError("env_server lost")
            return super().check_success()

    tk_g, _ = _make_toolkit(tmp_path / "ground_fail", image_size=16)
    obs_id = tk_g.execute_tool("data_state", {}).data["observation_id"]
    tk_g._refs.capture = _boom_capture  # type: ignore[method-assign]
    g_res = tk_g.execute_tool(
        "ground", {"pixel_xy": [5, 2], "observation_id": obs_id, "camera": "agentview"}
    )
    assert not g_res.is_error
    assert g_res.data["result"]["status"] == "infrastructure_error"
    assert g_res.data["result"]["motion_attempted"] is False
    assert g_res.data["_finish"] is True
    assert g_res.data["stop_reason"] == "execution_state_unknown"

    tk_f, env_f = _make_toolkit(
        tmp_path / "finish_fail", env=BrokenCheckEnv(image_size=16), image_size=16
    )
    env_f.fail_check = True
    f_res = tk_f.execute_tool("finish", {"status": "success", "summary": "done"})
    assert not f_res.is_error
    assert f_res.data["result"]["status"] == "infrastructure_error"
    assert f_res.data["result"]["motion_attempted"] is False
    assert f_res.data["_finish"] is True
    assert f_res.data["stop_reason"] == "execution_state_unknown"

    class StaticMolmo:
        def ground(self, image: np.ndarray, query: str) -> MolmoResult:
            del query
            h, w = image.shape[:2]
            return MolmoResult(found=True, point_xy=(5.0, 2.0), image_size=(w, h))

    tk_m, _ = _make_toolkit(
        tmp_path / "molmo_snap_fail",
        pointing_mode="molmo",
        molmo_client=StaticMolmo(),
        image_size=16,
    )
    tk_m._refs.capture = _boom_capture  # type: ignore[method-assign]
    m_res = tk_m.execute_tool("ground", {"query": "mug", "camera": "agentview"})
    assert not m_res.is_error
    assert m_res.data["result"]["status"] == "infrastructure_error"
    assert m_res.data["result"]["motion_attempted"] is False
    assert m_res.data["_finish"] is True
    assert m_res.data["stop_reason"] == "execution_state_unknown"


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        ("move_pose", {"xyz": [float("nan"), 0.0, 0.4]}),
        ("move_pose", {"xyz": [0.0, float("inf"), 0.4]}),
        ("move_pose", {"xyz": [0.0, 0.0, 0.4], "target_pitch": float("nan")}),
        ("move_pose", {"xyz": [0.0, 0.0, 0.4], "target_yaw": float("-inf")}),
        ("move_pose", {"quaternion_xyzw": [float("nan"), 0.0, 0.0, 1.0]}),
        ("move_pose", {"xyz": [0.0, 0.0, 0.4], "tol": float("nan")}),
        ("move_pose", {"xyz": [0.0, 0.0, 0.4], "step_clip": float("inf")}),
        ("move_pose", {"xyz": [0.0, 0.0, 0.4], "gripper": 1.5}),
        ("move_pose", {"xyz": [0.0, 0.0, 0.4], "gripper": float("nan")}),
        ("move_delta", {"dxyz": [float("nan"), 0.0, 0.0]}),
        ("move_delta", {"dxyz": [float("inf"), 0.0, 0.0]}),
        (
            "move_delta",
            {
                "dxyz": [0.0, 0.0, 0.0],
                "rotation_vector_world": [float("nan"), 0.0, 0.0],
            },
        ),
        ("move_delta", {"delta_pitch": float("nan")}),
        ("move_delta", {"delta_yaw": float("inf")}),
        ("move_delta", {"dxyz": [0.01, 0.0, 0.0], "gripper": -1.5}),
        ("set_gripper", {"gripper": 1.5}),
        ("set_gripper", {"gripper": -1.5}),
        ("set_gripper", {"gripper": float("nan")}),
        ("set_gripper", {"gripper": float("inf")}),
    ],
)
def test_non_finite_and_out_of_range_gripper_rejected_as_argument_error(
    tmp_path: Path, tool_name: str, tool_args: dict[str, Any]
):
    """NaN/Inf coordinates/angles/params and gripper outside [-1, 1] fail as argument_error without moving."""
    tk, env = _make_toolkit(tmp_path, image_size=16)
    res = tk.execute_tool(tool_name, tool_args)
    assert not res.is_error
    assert res.data["result"]["status"] == "argument_error"
    assert res.data["result"]["motion_attempted"] is False
    assert env.actions == []


def test_direct_calls_reject_nan_and_set_gripper_has_no_steps_upper_bound(
    tmp_path: Path,
):
    """Direct method calls also reject NaN/Inf/bad gripper; set_gripper keeps XR3 unbounded steps."""
    tk, env = _make_toolkit(tmp_path, image_size=16)
    obs_id = tk.execute_tool("data_state", {}).data["observation_id"]

    # Direct NaN offset_xyz in move_pose target.
    bad_offset = tk.execute_tool(
        "move_pose",
        {
            "target": {
                "pixel_xy": [8, 8],
                "observation_id": obs_id,
                "camera": "agentview",
                "offset_xyz": [0.0, float("nan"), 0.0],
            }
        },
    )
    assert bad_offset.data["result"]["status"] == "argument_error"
    assert env.actions == []

    # Direct method call bypasses Pydantic: defensive checks still return argument_error.
    direct_nan = tk.move_delta(dxyz=[float("nan"), 0.0, 0.0])
    assert direct_nan.data["result"]["status"] == "argument_error"
    assert env.actions == []

    direct_grip = tk.set_gripper(gripper=2.0, steps=1)
    assert direct_grip.data["result"]["status"] == "argument_error"
    assert env.actions == []

    # set_gripper steps has NO upper bound (XR3 parity: gt=0 only, no le= cap).
    grip_schema = {t.name: t.input_schema for t in tk.list_tools()}["set_gripper"]
    steps_prop = grip_schema["properties"]["steps"]
    assert "maximum" not in steps_prop and "exclusiveMaximum" not in steps_prop

    # Large steps value is accepted by schema and executes without argument_error.
    big_env = FakeLiberoEnv(image_size=16, truncate_after_steps=3)
    tk_big, _ = _make_toolkit(tmp_path / "big_steps", env=big_env, image_size=16)
    big_res = tk_big.execute_tool("set_gripper", {"gripper": 1.0, "steps": 250})
    assert big_res.data["result"]["status"] == "completed"
    assert big_res.data["result"]["execution"]["steps_used"] == 3
    assert len(big_env.actions) == 3


def test_post_motion_boundary_queries_native_success_exactly_once(tmp_path: Path):
    """Confirmed native success must not be invalidated by a second check_success RPC at the same boundary."""

    class DropOnSecondCheckEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.post_step_checks = 0
            self.stepped = False

        def step(self, action: np.ndarray):
            res = super().step(action)
            self.stepped = True
            return res

        def check_success(self) -> bool:
            if self.stepped:
                self.post_step_checks += 1
                if self.post_step_checks >= 2:
                    raise ConnectionError("env_server dropped on redundant 2nd check")
            return super().check_success()

    env = DropOnSecondCheckEnv(image_size=16, success_after_steps=1)
    tk, _ = _make_toolkit(tmp_path, env=env, image_size=16)

    res = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 1})
    assert not res.is_error
    assert env.post_step_checks == 1
    assert res.data["result"]["status"] == "completed"
    assert res.data["state"]["task_success"] is True
    assert res.data["_finish"] is True
    assert res.data["stop_reason"] == "native_task_success"
    assert res.data["status"] == "success"

    # Follow-up pre-motion check also queries check_success at most once when already terminal.
    env_pre = FakeLiberoEnv(image_size=16)
    pre_checks = 0

    def _counting_check() -> bool:
        nonlocal pre_checks
        pre_checks += 1
        return True

    tk_pre, _ = _make_toolkit(tmp_path / "pre", env=env_pre, image_size=16)
    env_pre.check_success = _counting_check  # type: ignore[method-assign]
    pre_res = tk_pre.execute_tool("set_gripper", {"gripper": 1.0, "steps": 1})
    assert pre_checks == 1
    assert pre_res.data["_finish"] is True
    assert pre_res.data["stop_reason"] == "native_task_success"
    assert pre_res.data["state"]["task_success"] is False


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        (
            "move_pose",
            {
                "quaternion_xyzw": (
                    Rotation.from_rotvec([0.0, 0.25, 0.0])
                    * Rotation.from_euler("x", np.pi)
                )
                .as_quat()
                .tolist(),
                "max_steps": 1,
            },
        ),
        ("move_pose", {"target_pitch": 0.25, "max_steps": 1}),
        ("move_delta", {"delta_yaw": 0.25, "max_steps": 1}),
    ],
)
def test_zero_quaternion_post_motion_readback_fails_closed_and_locks_control(
    tmp_path: Path, tool_name: str, tool_args: dict[str, Any]
):
    """Zero-norm post-motion quaternion must fail-close to execution_state_unknown and block follow-up actions."""

    class ZeroQuatAfterStepEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.corrupt_after_step = False
            self.raw_obs_after_step = 0

        def step(self, action: np.ndarray):
            res = super().step(action)
            self.corrupt_after_step = True
            return res

        def raw_obs(self) -> dict[str, Any]:
            obs = super().raw_obs()
            if self.corrupt_after_step:
                self.raw_obs_after_step += 1
                # 1st post-step raw_obs is inside motion primitive; 2nd is post-motion boundary capture.
                if self.raw_obs_after_step >= 2:
                    obs["robot0_eef_quat"] = np.zeros(4, dtype=np.float64)
            return obs

    tk, env = _make_toolkit(
        tmp_path, env=ZeroQuatAfterStepEnv(image_size=16), image_size=16
    )
    res = tk.execute_tool(tool_name, tool_args)
    assert not res.is_error
    assert len(env.actions) == 1
    r = res.data["result"]
    assert r["status"] == "infrastructure_error"
    assert r["motion_attempted"] is True
    assert "post-motion orientation check failed" in r["error"]
    assert res.data["_finish"] is True
    assert res.data["stop_reason"] == "execution_state_unknown"
    assert res.data["status"] == "failure"

    # Follow-up gripper call must be blocked with zero additional env steps.
    steps_before = len(env.actions)
    followup = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 1})
    assert not followup.is_error
    assert followup.data["result"]["status"] == "infrastructure_error"
    assert followup.data["result"]["motion_attempted"] is False
    assert followup.data["_finish"] is True
    assert followup.data["stop_reason"] == "execution_state_unknown"
    assert len(env.actions) == steps_before


def test_snapshot_observation_images_preserves_refs(tmp_path: Path) -> None:
    tk, _ = _make_toolkit(tmp_path, image_size=16)
    obs_res = tk.execute_tool("observe", {})
    assert not obs_res.is_error
    agent_ref = obs_res.data["state"]["observation_refs"][0]["ref"]
    # Perform a motion ACT so _acts_since_observe becomes True and a new obs exists.
    move_res = tk.execute_tool(
        "move_delta",
        {"dxyz": [0.01, 0.0, 0.0], "gripper": "hold", "max_steps": 1},
    )
    assert not move_res.is_error
    assert tk._acts_since_observe is True
    last_observed_before = tk._last_observed_id

    metas, pngs = tk.snapshot_observation_images()
    assert len(metas) == 2 and len(pngs) == 2
    assert tk._acts_since_observe is True
    assert tk._last_observed_id == last_observed_before
    # Prior data_read ref remains valid because snapshot_observation_images did not clear _refs.
    read_res = tk.execute_tool("data_read", {"ref": agent_ref})
    assert not read_res.is_error


def test_capture_live_observation_images_and_refresh_for_replan(tmp_path: Path) -> None:
    tk, _ = _make_toolkit(tmp_path, image_size=16)
    obs1 = tk.execute_tool("observe", {})
    assert not obs1.is_error
    obs_id_before = obs1.data["state"]["observation_id"]
    ref_before = obs1.data["state"]["observation_refs"][0]["ref"]

    # Live poll does not advance cached observation_id or clear active refs.
    live_metas, live_pngs = tk.capture_live_observation_images()
    assert len(live_metas) == 2 and len(live_pngs) == 2
    assert live_metas[0]["live_poll"] is True
    assert tk._observations.get().observation_id == obs_id_before
    assert not tk.execute_tool("data_read", {"ref": ref_before}).is_error

    # Replan refresh captures a fresh observation_id so next observe() rotates refs.
    assert tk.refresh_observation_for_replan() is True
    assert tk._observations.get().observation_id != obs_id_before
    obs2 = tk.execute_tool("observe", {})
    assert not obs2.is_error
    assert obs2.data["state"]["observation_id"] != obs_id_before
    assert obs2.data["state"]["observation_refs"][0]["ref"] != ref_before


def test_libero_env_facade_serializes_pipe_rpcs() -> None:
    """Pipe-backed LiberoEnvFacade methods must not bypass RpcFacade's write lock."""
    from components.sim.libero.env_server import LiberoEnvFacade

    class _DummyEnv:
        workers: list[Any] = []

    facade = LiberoEnvFacade(_DummyEnv(), meta={"suite": "libero_spatial"})
    assert facade._readonly_methods == {"env.get_env_meta"}
    for method in (
        "env.render_camera",
        "env.get_camera_meta",
        "env.check_success",
        "env.get_pad_contacts",
        "env.get_task_language",
        "env.step",
        "env.chunk_step",
    ):
        assert method in facade._rpc
        assert method not in facade._readonly_methods


def test_lento_step_observer_hook_emits_raw_top_down_frames_and_telemetry(
    tmp_path: Path,
) -> None:
    """Every env.step in move_pose, move_delta, and set_gripper notifies step observer."""
    tk, env = _make_toolkit(tmp_path, image_size=16)

    # Encode a column gradient in Pi0-oriented main_images/wrist_images (horizontally mirrored).
    orig_obs = env._obs

    def _gradient_obs() -> dict[str, Any]:
        obs = orig_obs()
        grad = np.zeros((16, 16, 3), dtype=np.uint8)
        grad[:, :, 0] = np.arange(16, dtype=np.uint8)[None, :]
        obs["main_images"] = grad.copy()
        obs["wrist_images"] = (grad * 2).copy()
        return obs

    env._obs = _gradient_obs

    captured: list[dict[str, Any]] = []
    tk.set_act_step_observer(lambda payload: captured.append(dict(payload)))

    res_pose = tk.execute_tool(
        "move_pose",
        {
            "xyz": [0.05, 0.0, 0.40],
            "max_steps": 5,
            "step_clip": 0.02,
            "tol": 0.005,
        },
    )
    assert not res_pose.is_error
    pose_steps = res_pose.data["result"]["execution"]["steps_used"]
    assert pose_steps > 0
    assert len(captured) == pose_steps
    assert [item["step_index"] for item in captured] == list(range(1, pose_steps + 1))
    assert captured[0]["target_pos"] == [0.05, 0.0, 0.4]
    assert len(captured[0]["eef_pos"]) == 3
    assert len(captured[0]["gripper_qpos"]) == 2
    assert len(captured[0]["frames"]) == 2
    assert [f["camera"] for f in captured[0]["frames"]] == ["agentview", "eye_in_hand"]
    # Raw RGB arrays (not PNG bytes), horizontally flipped from Pi0 to top-down orientation.
    agent_rgb = captured[0]["frames"][0]["rgb"]
    wrist_rgb = captured[0]["frames"][1]["rgb"]
    assert isinstance(agent_rgb, np.ndarray) and agent_rgb.shape == (16, 16, 3)
    assert agent_rgb.dtype == np.uint8
    assert int(agent_rgb[0, 0, 0]) == 15 and int(agent_rgb[0, 15, 0]) == 0
    assert int(wrist_rgb[0, 0, 0]) == 30 and int(wrist_rgb[0, 15, 0]) == 0

    before_delta = len(captured)
    res_delta = tk.execute_tool(
        "move_delta",
        {
            "dxyz": [0.0, 0.04, 0.0],
            "gripper": "hold",
            "max_steps": 6,
            "step_clip": 0.02,
        },
    )
    assert not res_delta.is_error
    delta_steps = res_delta.data["result"]["execution"]["steps_used"]
    assert delta_steps > 0
    delta_items = captured[before_delta:]
    assert len(delta_items) == delta_steps
    assert [item["step_index"] for item in delta_items] == list(
        range(1, delta_steps + 1)
    )
    assert "target_pos" in delta_items[0]

    before_grip = len(captured)
    res_grip = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 3})
    assert not res_grip.is_error
    grip_items = captured[before_grip:]
    assert len(grip_items) == 3
    assert [item["step_index"] for item in grip_items] == [1, 2, 3]
    assert "target_pos" not in grip_items[0]
    assert [item["control_steps"] for item in captured] == list(
        range(1, len(captured) + 1)
    )

    # Clearing the hook stops notifications cleanly.
    tk.set_act_step_observer(None)
    count_before = len(captured)
    assert not tk.execute_tool("set_gripper", {"gripper": -1.0, "steps": 2}).is_error
    assert len(captured) == count_before


@pytest.mark.parametrize(
    ("native_success", "terminated", "truncated", "expected"),
    [
        (True, False, False, False),
        (False, False, False, False),
        (False, True, False, True),
        (True, True, False, True),
        (True, False, True, False),
        (True, True, True, False),
    ],
)
def test_state_task_success_tracks_env_termination_not_oracle(
    tmp_path: Path,
    native_success: bool,
    terminated: bool,
    truncated: bool,
    expected: bool,
) -> None:
    """Model-visible state['task_success'] reflects terminated and not truncated, never the oracle."""
    check_calls = 0

    class CountingEnv(FakeLiberoEnv):
        def check_success(self) -> bool:
            nonlocal check_calls
            check_calls += 1
            return super().check_success()

    tk, env = _make_toolkit(tmp_path, env=CountingEnv(image_size=16), image_size=16)
    env.native_success = native_success
    env.terminated = terminated
    env.truncated = truncated
    if native_success:
        tk._solved = True

    before = check_calls
    state = tk.execute_tool("data_state", {}).data
    obs_state = tk.execute_tool("observe", {}).data["state"]
    assert check_calls == before
    assert state["task_success"] is expected
    assert obs_state["task_success"] is expected


def test_finish_and_fallback_snapshot_keep_oracle_out_of_state(tmp_path: Path) -> None:
    """finish() keeps native grading while state['task_success'] and fallback snapshot avoid oracle leakage."""
    tk, env = _make_toolkit(tmp_path, image_size=16)
    env.native_success = True
    env.terminated = False
    env.truncated = False

    done = tk.execute_tool("finish", {"status": "success", "summary": "done"})
    assert done.data["result"]["status"] == "completed"
    assert done.data["result"]["task_success"] is True
    assert done.data["_finish"] is True
    assert done.data["state"]["task_success"] is False

    # Fallback snapshot after a snapshot error also does not leak _solved.
    def _boom(_obs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("snapshot unavailable")

    tk._refs.capture = _boom  # type: ignore[method-assign]
    fallback = tk._safe_snapshot_state(fallback_observation_id="obs_0")
    assert tk._solved is True
    assert fallback["task_success"] is False
    assert fallback["environment_terminal"] is False
