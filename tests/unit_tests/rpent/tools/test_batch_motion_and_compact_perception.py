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

"""Unit tests for Toolkit fault latching, CompactPerception, BatchMotion, and build_robot_toolkit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

from robots.metaworld.adapter import build_metaworld_toolkit
from rpent.components.env.scene import (
    SceneCache,
    bind_episode,
    resolve_render_quality,
)
from rpent.session import EnvState
from rpent.spatial.calibration import Coordinates
from rpent.spatial.orientation import rotvec_to_rotmat, rpy_to_rotmat
from rpent.tools import BaseToolProvider, Toolkit, ToolResult, tool
from rpent.tools.assembly import build_robot_toolkit
from rpent.tools.compact_perception import surface_geometry
from rpent.tools.media import display_shape, png_shape
from rpent.tools.motion import ServoConvergence
from rpent.tools.perception import PerceptionToolProvider
from rpent.tools.robot import (
    ArmSpec,
    BatchMotionToolProvider,
    CalibratedFrame,
    InMemoryObservationStore,
    MotionToolProvider,
    ObservationToolProvider,
    RobotSnapshot,
)


@dataclass
class _FakeSegResult:
    found: bool
    mask: np.ndarray | None = None
    score: float | None = 0.95
    reason: str | None = None
    box: list[float] | None = None


class _FakeBatchSam3:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.single_calls: list[tuple[str | None, list[int] | None]] = []
        self.batch_calls: list[list[str]] = []

    def _mask(self, h: int = 32, w: int = 40) -> np.ndarray:
        mask = np.zeros((h, w), dtype=bool)
        mask[8:20, 10:28] = True
        return mask

    def segment(
        self,
        image: bytes,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> _FakeSegResult:
        del min_score
        self.single_calls.append((text_prompt, point))
        if self.fail:
            raise RuntimeError("sam3 backend down")
        shape = png_shape(image) or (32, 40)
        return _FakeSegResult(found=True, mask=self._mask(*shape), score=0.92)

    def segment_texts(
        self, image: bytes, prompts: list[str], *, min_score: float = 0.2
    ) -> list[_FakeSegResult]:
        del min_score
        self.batch_calls.append(list(prompts))
        if self.fail:
            raise RuntimeError("sam3 batch down")
        shape = png_shape(image) or (32, 40)
        return [
            _FakeSegResult(found=True, mask=self._mask(*shape), score=0.9 - 0.05 * i)
            for i in range(len(prompts))
        ]


def _make_frame(
    camera: str,
    step: int,
    *,
    h: int = 32,
    w: int = 40,
    with_3d: bool = True,
    world_offset: tuple[float, float, float] = (0.5, 0.1, 0.2),
) -> CalibratedFrame:
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    if not with_3d:
        return CalibratedFrame(
            camera=camera,
            step=step,
            world_frame_id="sim_world",
            rgb=rgb,
            require_3d=False,
        )
    ys, xs = np.mgrid[0:h, 0:w]
    world = np.zeros((h, w, 3), dtype=np.float64)
    world[..., 0] = world_offset[0] + xs * 0.004
    world[..., 1] = world_offset[1] + ys * 0.001
    world[..., 2] = world_offset[2] + (ys - h / 2) * 0.0005
    return CalibratedFrame(
        camera=camera,
        step=step,
        world_frame_id="sim_world",
        rgb=rgb,
        world_xyz=world,
    )


class _FakePoseAdapter:
    """In-memory 6-DoF PoseArmDriver + GripperDriver + ObservationSource."""

    def __init__(
        self,
        *,
        arms: tuple[str, ...] = ("default",),
        cameras: tuple[str, ...] = ("overview", "wrist"),
        gripper_contact: bool = False,
        stalled_move: bool = False,
        with_3d: bool = True,
        frame_h: int = 32,
        frame_w: int = 40,
    ) -> None:
        self.spec = ArmSpec(
            arms=arms,
            control_frame="base",
            dof_mode="6dof",
            max_steps_per_move=40,
            default_max_steps=30,
            position_tol_m=0.004,
            rotation_tol_rad=0.02,
        )
        self.cameras = cameras
        self.gripper_contact = gripper_contact
        self.stalled_move = stalled_move
        self.with_3d = with_3d
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
            arm: (
                np.array([0.4, 0.0, 0.25], dtype=np.float64),
                rpy_to_rotmat([np.pi, 0.0, 0.0]),
            )
            for arm in arms
        }
        self.openings: dict[str, float] = dict.fromkeys(arms, 1.0)
        self.coordinates = Coordinates(
            origin=np.array([0.1, 0.0, 0.0]),
            rotation=np.eye(3),
            table_height_m=0.05,
        )
        self.done = False
        self.success = False
        self.capture_log: list[str] = []

    def capture(self) -> RobotSnapshot:
        frames = {cam: self.lazy_capture(cam, 0) for cam in self.cameras}
        return RobotSnapshot(
            step=0,
            proprio={"task": "pick red block"},
            frames=frames,
            terminated=self.success,
            truncated=self.done and not self.success,
            success=self.success,
            extras={"frame_version": self.coordinates.version},
        )

    def lazy_capture(self, camera: str, step: int) -> CalibratedFrame:
        self.capture_log.append(camera)
        return _make_frame(
            camera,
            step,
            h=self.frame_h,
            w=self.frame_w,
            with_3d=self.with_3d,
        )

    def get_eef_pose(
        self, arm: str = "default"
    ) -> tuple[np.ndarray, np.ndarray | None]:
        pos, rot = self.poses[arm]
        return pos.copy(), rot.copy()

    def step_cartesian(
        self,
        delta_xyz: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        self.step_pose(delta_xyz, np.zeros(3), arm=arm, gripper=gripper)

    def step_pose(
        self,
        delta_xyz: np.ndarray,
        delta_rotvec: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        del gripper
        if self.stalled_move:
            return
        pos, rot = self.poses[arm]
        step_p = np.clip(delta_xyz, -0.05, 0.05)
        rot_norm = float(np.linalg.norm(delta_rotvec))
        step_r = delta_rotvec if rot_norm <= 0.25 else delta_rotvec * (0.25 / rot_norm)
        self.poses[arm] = (pos + step_p, rotvec_to_rotmat(step_r) @ rot)

    def set_gripper(
        self, value: float, *, arm: str = "default", steps: int = 10
    ) -> dict[str, Any]:
        del steps
        if self.gripper_contact and value < 0.5:
            self.openings[arm] = 0.42
            return {
                "status": "partial",
                "reason": "blocked",
                "opening_error": 0.42,
                "env_steps": 5,
            }
        self.openings[arm] = float(value)
        return {"status": "reached", "opening_error": 0.0, "env_steps": 3}

    def is_done(self) -> bool:
        return self.done or self.success

    def solved(self) -> bool:
        return self.success

    def progress(self) -> float:
        return 1.0 if self.success else 0.5


def test_toolkit_fault_latching_and_bind_episode_scene_discard(tmp_path: Path) -> None:
    state = EnvState(tmp_path)
    calls = 0

    class _Provider(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("faulty")

        @tool(readonly=False, observation_mode="none", uncertain_on_error=True)
        def act(self, x: int) -> ToolResult:
            nonlocal calls
            calls += 1
            if x < 0:
                raise RuntimeError("sim crashed")
            return ToolResult(data={"ok": x})

    kit = Toolkit(
        state=state,
        memory=None,
        include_common_tools=False,
        latch_uncertain_failures=True,
    )
    kit.mount(_Provider())

    class _Scene:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    cache = SceneCache()
    with cache.use("k", _Scene) as scene:
        with bind_episode(kit, cache=cache):
            ok = kit.execute_tool("act", {"x": 1})
            assert ok.data == {"ok": 1}
            boom = kit.execute_tool("act", {"x": -1})
            assert boom.execution_uncertain is True
            assert kit.infrastructure_error is not None
            # Invalid arguments still fail validation before fault short-circuit.
            bad = kit.execute_tool("act", {"x": "bad"})
            assert "error" in bad.data and "no longer usable" not in bad.data["error"]
            # Valid calls are short-circuited without invoking the handler again.
            blocked = kit.execute_tool("act", {"x": 2})
            assert blocked.data == {"error": "episode is no longer usable"}
            assert blocked.execution_uncertain is True
            assert calls == 2
            status = kit.episode_status()
            assert status is not None
            assert status["done"] is True
            assert status["success"] is False
            assert status["completion"] == {
                "status": "error",
                "reason": "infrastructure_error",
            }
            assert kit.solved() is False
        assert scene.closed is True
    assert (tmp_path / "infrastructure_error.json").exists()
    cache.close()


def test_resolve_render_quality(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RPENT_RENDER_QUALITY", raising=False)
    assert resolve_render_quality(None) == "fast"
    monkeypatch.setenv("RPENT_RENDER_QUALITY", "HIGH")
    assert resolve_render_quality(None) == "high"
    assert resolve_render_quality("fast") == "fast"
    with pytest.raises(ValueError, match="fast or high"):
        resolve_render_quality("ultra")


def test_observation_lazy_single_camera_and_display_size() -> None:
    adapter = _FakePoseAdapter(frame_h=120, frame_w=160)
    store = InMemoryObservationStore(cameras=adapter.cameras)
    obs = ObservationToolProvider(
        store,
        source=adapter,
        solved_fn=adapter.solved,
        progress_fn=adapter.progress,
        service_errors_fn=lambda: [{"service": "sam3", "error": "timeout"}],
        display_size=64,
        cameras=adapter.cameras,
        lazy_capture=adapter.lazy_capture,
    )
    step = obs.record_lazy_state(
        RobotSnapshot(step=0, proprio={"k": 1}, frames={}, extras={"frame_version": 0})
    )
    assert step == 0
    assert adapter.capture_log == []

    pairs, summaries, resolved = obs.collect_views("wrist", step=0)
    assert resolved == 0
    assert adapter.capture_log == ["wrist"]
    assert summaries == [{"camera": "wrist", "size": [48, 64]}]
    assert png_shape(pairs[0][0]) == display_shape((120, 160), 64) == (48, 64)

    status = obs.episode_status()
    assert status is not None
    assert status["progress"] == 0.5
    assert status["service_errors"] == [{"service": "sam3", "error": "timeout"}]


def test_compact_perception_batching_coordinates_and_rgb_fallback() -> None:
    adapter = _FakePoseAdapter(frame_h=64, frame_w=80)
    sam3 = _FakeBatchSam3()
    kit = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        sam3_client=sam3,
        coordinates=lambda: adapter.coordinates,
        lazy_capture=adapter.lazy_capture,
        display_size=40,
        solved_fn=adapter.solved,
        progress_fn=adapter.progress,
        freeze=True,
    )
    try:
        # Batch two text segment queries on the same frame -> coalesced into one RPC.
        results = kit.execute_readonly_batch(
            [
                ("segment", {"prompt": "red block", "camera": "overview"}),
                ("segment", {"prompt": "blue bowl", "camera": "overview"}),
            ]
        )
        assert len(sam3.batch_calls) == 1
        assert sam3.batch_calls[0] == ["red block", "blue bowl"]
        assert sam3.single_calls == []
        assert all(r.images == [] for r in results)  # No red overlay attached.
        first = results[0].data
        assert "mask_id" in first
        mask_id = first["mask_id"]
        assert "world_xyz" in first and "top_z_m" in first and "size_xyz_m" in first
        assert "axis_yaw" in first

        # Back-project by mask_id, pixel, and box in displayed (32, 40) coordinates.
        by_mask = kit.execute_tool("back_project", {"mask_id": mask_id})
        assert by_mask.data["world_xyz"] == first["world_xyz"]
        assert by_mask.data["capture_frame_version"] == 0
        assert by_mask.data["frame_version"] == 0

        by_pixel = kit.execute_tool(
            "back_project", {"pixel": [10, 15], "camera": "overview", "step": 0}
        )
        assert "world_xyz" in by_pixel.data

        by_box = kit.execute_tool(
            "back_project",
            {
                "box": [4, 5, 16, 20],
                "camera": "overview",
                "step": 0,
                "z_range_m": [-0.5, 1.0],
            },
        )
        assert "world_xyz" in by_box.data

        # Advance mounting frame version -> historical query reports new frame_version vs capture_frame_version.
        moved = Coordinates(
            origin=np.array([0.2, 0.0, 0.0]),
            rotation=np.eye(3),
            table_height_m=0.05,
        ).after(adapter.coordinates)
        adapter.coordinates = moved
        shifted = kit.execute_tool("back_project", {"mask_id": mask_id})
        assert shifted.data["capture_frame_version"] == 0
        assert shifted.data["frame_version"] == 1
        assert shifted.data["world_xyz"][0] == pytest.approx(
            first["world_xyz"][0] - 0.1, abs=1e-3
        )
    finally:
        kit.close()

    # RGB-only fallback returns mask_id and geometry_unavailable without crashing.
    rgb_adapter = _FakePoseAdapter(with_3d=False)
    rgb_kit = build_robot_toolkit(
        source=rgb_adapter,
        arm=rgb_adapter,
        gripper=rgb_adapter,
        cameras=rgb_adapter.cameras,
        depth_cameras=(),
        preset="compact_batch",
        in_memory=True,
        sam3_client=_FakeBatchSam3(),
    )
    try:
        assert "back_project" not in {t.name for t in rgb_kit.list_tools()}
        seg = rgb_kit.execute_tool("segment", {"prompt": "cup"})
        assert "mask_id" in seg.data
        assert seg.data["geometry_unavailable"] == "missing_depth"
        assert "world_xyz" not in seg.data
    finally:
        rgb_kit.close()

    # Standard PerceptionToolProvider also registers mask_id and records service_errors.
    store = InMemoryObservationStore(cameras=("overview",))
    store.record_step({"overview": _make_frame("overview", 0)})
    std_ok = PerceptionToolProvider(
        store, segmenter=_FakeBatchSam3(), render_overlay=False
    )
    ok_res = std_ok.segment(camera="overview", prompt="block")
    assert ok_res.data["found"] is True
    assert store.get_mask(ok_res.data["mask_id"]) is not None

    std_fail = PerceptionToolProvider(
        store, segmenter=_FakeBatchSam3(fail=True), render_overlay=False
    )
    fail_res = std_fail.segment(camera="overview", prompt="block")
    assert fail_res.data["status"] == "error"
    assert len(std_fail.service_errors) == 1
    assert surface_geometry(np.zeros((3, 3))) is None


def test_batch_motion_gripper_continuation_orientation_only_and_early_stop() -> None:
    adapter = _FakePoseAdapter(gripper_contact=True)
    kit = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        coordinates=lambda: adapter.coordinates,
        lazy_capture=adapter.lazy_capture,
        display_size=32,
        solved_fn=adapter.solved,
        state_fn=lambda: {
            "pose": {
                "xyz": adapter.coordinates.points(adapter.poses["default"][0])
                .round(4)
                .tolist(),
                "orientation_rpy": [3.142, 0.0, 0.5],
            },
            "opening": adapter.openings["default"],
            "jaw_mm": 42.5,
        },
    )
    try:
        adapter.capture_log.clear()
        # 1) Pure orientation move (xyz=None) -> 2) blocked gripper contact (must continue!) -> 3) lift.
        res = kit.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {"action": "move_to", "orientation_rpy": [3.14159, 0.0, 0.5]},
                    {"action": "set_gripper", "opening": 0.0},
                    {"action": "move_to", "xyz": [0.35, 0.05, 0.35]},
                ],
                "observe": "wrist",
            },
        )
        assert res.data["status"] == "completed"
        assert res.data["executed_count"] == 3
        assert res.data["stopped_at"] == 2
        assert res.data["stop_reason"] is None
        assert res.data["final_state"]["opening"] == 0.42
        assert res.data["final_state"]["jaw_mm"] == 42.5
        assert res.data["results"][0]["status"] == "reached"
        assert res.data["results"][1]["status"] == "partial"
        assert res.data["results"][1]["reason"] == "blocked"
        assert res.data["results"][2]["status"] == "reached"
        # Only the explicitly requested camera was rendered once at the end of the batch.
        assert adapter.capture_log == ["wrist"]
        assert len(res.images) == 1
        assert res.data["observation"]["camera"] == "wrist"
    finally:
        kit.close()

    # Motion partial stops the batch early.
    stalled = _FakePoseAdapter(stalled_move=True)
    stalled_kit = build_robot_toolkit(
        source=stalled,
        arm=stalled,
        gripper=stalled,
        cameras=stalled.cameras,
        preset="batch_primitive",
        in_memory=True,
        convergence=ServoConvergence(stall_steps=2),
    )
    try:
        res = stalled_kit.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {"action": "move_to", "xyz": [0.9, 0.0, 0.5]},
                    {"action": "set_gripper", "opening": 0.0},
                ],
                "observe": "none",
            },
        )
        assert res.data["status"] == "stopped"
        assert res.data["executed_count"] == 1
        assert res.data["stopped_at"] == 0
        assert res.data["stop_reason"] == "stalled"
        assert res.images == []
    finally:
        stalled_kit.close()


def test_batch_motion_dual_arm_and_extra_actions() -> None:
    adapter = _FakePoseAdapter(arms=("left", "right"))
    base_moves: list[float] = []

    class _BaseMove(BaseModel):
        model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
        action: Literal["move_base"]
        dx_m: float

    provider = BatchMotionToolProvider(
        arm=adapter,
        gripper=adapter,
        extra_actions=[
            (
                _BaseMove,
                lambda item: base_moves.append(item.dx_m) or {"status": "reached"},
            )
        ],
    )
    kit = Toolkit(memory=None, include_common_tools=False)
    kit.mount(provider)
    res = kit.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "move_to", "arm": "left", "xyz": [0.45, 0.0, 0.25]},
                {"action": "set_gripper", "arm": "right", "opening": 0.2},
                {"action": "move_base", "dx_m": 0.15},
            ]
        },
    )
    assert res.data["status"] == "completed"
    assert res.data["executed_count"] == 3
    assert base_moves == [0.15]


def test_unified_coordinates_across_all_presets() -> None:
    """Standard MotionToolProvider and PerceptionToolProvider honor optional Coordinates."""
    for preset in ("primitive", "batch_primitive"):
        adapter = _FakePoseAdapter()
        sam3 = _FakeBatchSam3()
        kit = build_robot_toolkit(
            source=adapter,
            arm=adapter,
            gripper=adapter,
            cameras=adapter.cameras,
            preset=preset,
            in_memory=True,
            sam3_client=sam3,
            coordinates=lambda a=adapter: a.coordinates,
            lazy_capture=adapter.lazy_capture,
            solved_fn=adapter.solved,
        )
        try:
            # 1) PerceptionToolProvider back_project + segment transform into mounting frame.
            bp = kit.execute_tool(
                "back_project",
                {
                    "camera": "overview",
                    "step": 0,
                    "selection": {"image_shape": [32, 40], "points_rc": [[10, 10]]},
                },
            )
            assert bp.data["frame_version"] == 0
            # Raw sim world at (row=10, col=10): (0.5 + 0.04, 0.1 + 0.01, 0.2 - 0.003).
            # Subtract base origin (0.1, 0.0, 0.0) -> x = 0.44.
            assert bp.data["samples_xyz"][0][0] == pytest.approx(0.44, abs=1e-4)

            seg = kit.execute_tool("segment", {"camera": "overview", "prompt": "block"})
            assert seg.data["frame_version"] == 0
            assert seg.data["world_xyz"][0] == pytest.approx(0.474, abs=1e-2)

            # 2) Motion moves to base-frame [0.35, 0.0, 0.25] -> world [0.45, 0.0, 0.25].
            if preset == "primitive":
                mv = kit.execute_tool(
                    "move_to",
                    {"target_xyz": [0.35, 0.0, 0.25]},
                )
                assert mv.data["tool_result"]["reached"] is True
                assert mv.data["tool_result"]["frame_version"] == 0
                assert mv.data["tool_result"]["final_xyz"][0] == pytest.approx(
                    0.35, abs=5e-3
                )
            else:
                mv = kit.execute_tool(
                    "execute_actions",
                    {"actions": [{"action": "move_to", "xyz": [0.35, 0.0, 0.25]}]},
                )
                assert mv.data["status"] == "completed"
                assert mv.data["final_state"]["pose"]["xyz"][0] == pytest.approx(
                    0.35, abs=5e-3
                )
            assert adapter.poses["default"][0][0] == pytest.approx(0.45, abs=5e-3)
        finally:
            kit.close()


def test_metaworld_adapter_runs_all_orthogonal_presets(tmp_path: Path) -> None:
    class _FakeMetaWorldEnv:
        def __init__(self) -> None:
            self.pos = np.array([0.0, 0.6, 0.2], dtype=np.float64)
            self.opening = 1.0
            self.steps = 0
            self.last_obs = self.get_obs()

        def get_obs(self) -> dict[str, Any]:
            rgb = np.full((24, 32, 3), 100, dtype=np.uint8)
            depth = np.full((24, 32), 0.8, dtype=np.float32)
            return {
                "rgb": rgb,
                "depth": depth,
                "camera": {
                    "intrinsics": [
                        [32.0, 0.0, 16.0],
                        [0.0, 32.0, 12.0],
                        [0.0, 0.0, 1.0],
                    ],
                    "rotation_world_from_camera": np.eye(3).tolist(),
                    "position_world": [0.0, 0.0, 1.0],
                    "clip_range": [0.05, 5.0],
                },
                "eef_position": self.pos.tolist(),
                "gripper_opening": self.opening,
                "instruction": "reach the red puck",
                "steps": self.steps,
                "terminated": False,
                "truncated": False,
                "success": False,
            }

        def step(
            self, action: list[float]
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            self.steps += 1
            self.pos = self.pos + np.asarray(action[:3], dtype=np.float64) * 0.01
            self.opening = float(np.clip((1.0 - action[3]) / 2.0, 0.0, 1.0))
            self.last_obs = self.get_obs()
            return self.last_obs, 0.0, False, False, {}

        def is_success(self) -> bool:
            return False

    class _FakeWam:
        def predict(self, obs: dict[str, Any]) -> dict[str, Any]:
            del obs
            return {"actions": [np.array([0.1, 0.0, 0.0, -1.0])]}

    # 1) primitive + disk
    kit_prim = build_metaworld_toolkit(
        runtime_kwargs={"env_client": _FakeMetaWorldEnv()},
        state_output_dir=tmp_path / "disk",
        in_memory=False,
        preset="primitive",
    )
    assert {"view_env_state", "move_to", "set_gripper", "back_project"} <= {
        t.name for t in kit_prim.list_tools()
    }
    kit_prim.close()

    # 2) batch_primitive + in_memory
    kit_batch = build_metaworld_toolkit(
        runtime_kwargs={"env_client": _FakeMetaWorldEnv()},
        in_memory=True,
        preset="batch_primitive",
    )
    assert {"view_env_state", "execute_actions", "back_project"} <= {
        t.name for t in kit_batch.list_tools()
    }
    batch_res = kit_batch.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "move_to", "xyz": [0.02, 0.6, 0.2]},
                {"action": "set_gripper", "opening": 0.0},
            ],
            "observe": "primary",
        },
    )
    assert batch_res.data["status"] == "completed"
    assert batch_res.data["executed_count"] == 2
    assert len(batch_res.images) == 1
    kit_batch.close()

    # 3) hybrid + in_memory
    kit_hybrid = build_metaworld_toolkit(
        runtime_kwargs={"env_client": _FakeMetaWorldEnv(), "wam_client": _FakeWam()},
        in_memory=True,
        preset="hybrid",
    )
    assert "wam_act" in {t.name for t in kit_hybrid.list_tools()}
    kit_hybrid.close()

    # 4) compact_batch + in_memory + display_size
    kit_rua = build_metaworld_toolkit(
        runtime_kwargs={
            "env_client": _FakeMetaWorldEnv(),
            "sam3_client": _FakeBatchSam3(),
        },
        in_memory=True,
        preset="compact_batch",
        display_size=16,
    )
    assert {t.name for t in kit_rua.list_tools()} == {
        "view_env",
        "segment",
        "back_project",
        "execute_actions",
    }
    view = kit_rua.execute_tool("view_env", {"camera": "primary"})
    assert png_shape(view.images[0]) == (12, 16)
    kit_rua.close()

    # 5) primitive + in_memory without SAM3 preserves historical view_env_state(step=0)
    kit_mem = build_metaworld_toolkit(
        runtime_kwargs={"env_client": _FakeMetaWorldEnv()},
        in_memory=True,
        preset="primitive",
    )
    kit_mem.execute_tool("move_to", {"target_xyz": [0.02, 0.6, 0.2]})
    kit_mem.execute_tool("move_to", {"target_xyz": [0.04, 0.6, 0.2]})
    hist = kit_mem.execute_tool("view_env_state", {"step": 0})
    assert not hist.is_error
    assert len(hist.images) == 1
    kit_mem.close()


def test_disk_backed_batch_and_surface_presets_execute_without_lazy_error(
    tmp_path: Path,
) -> None:
    for preset in ("batch_primitive", "compact_batch"):
        adapter = _FakePoseAdapter()
        kit = build_robot_toolkit(
            source=adapter,
            arm=adapter,
            gripper=adapter,
            cameras=("overview", "wrist"),
            preset=preset,  # type: ignore[arg-type]
            in_memory=False,
            state_output_dir=tmp_path / preset,
            solved_fn=lambda: False,
        )
        res = kit.execute_tool(
            "execute_actions",
            {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}]},
        )
        assert not res.is_error
        assert not res.execution_uncertain
        assert kit.infrastructure_error is None
        assert res.data["status"] == "completed"
        kit.close()


def test_episode_status_short_circuits_before_probing_live_hooks_after_fault(
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = _FakePoseAdapter()
    sim_dead = False

    def _boom_move(*_args: Any, **_kwargs: Any) -> None:
        nonlocal sim_dead
        sim_dead = True
        raise RuntimeError("sim RPC dead")

    def _solved() -> bool:
        if sim_dead:
            raise RuntimeError("solved RPC crashed after sim died")
        return False

    def _progress() -> float:
        if sim_dead:
            raise RuntimeError("progress RPC crashed after sim died")
        return 0.0

    adapter.step_pose = _boom_move  # type: ignore[method-assign]
    kit = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        sam3_client=_FakeBatchSam3(fail=True),
        solved_fn=_solved,
        progress_fn=_progress,
    )
    kit.execute_tool("segment", {"prompt": "cup"})
    with caplog.at_level("ERROR", logger="rpent.tools.robot.batch_motion"):
        res = kit.execute_tool(
            "execute_actions",
            {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}]},
        )
    assert res.execution_uncertain is True
    assert "RuntimeError: sim RPC dead" in str(res.data["stop_reason"])
    assert any(
        "sim RPC dead" in rec.getMessage()
        or (rec.exc_info and "sim RPC dead" in str(rec.exc_info[1]))
        for rec in caplog.records
    )
    assert kit.infrastructure_error is not None
    assert "RuntimeError: sim RPC dead" in kit.infrastructure_error["message"]
    assert kit.solved() is False
    status = kit.episode_status()
    assert status is not None
    assert status["completion"] == {"status": "error", "reason": "infrastructure_error"}
    assert status["infrastructure_error"] == kit.infrastructure_error
    assert len(status["service_errors"]) == 1
    kit.close()

    # Queued call waiting on the scheduler lease sees the latched fault and never runs.
    import threading

    started_evt = threading.Event()
    release_evt = threading.Event()
    second_ran = False

    class _ConcurrentProvider(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("concurrent.test")

        @tool(readonly=False, lock_group="robot", observation_mode="none")
        def fail_first(self) -> ToolResult:
            """Signal started, wait, then fail uncertainly."""
            started_evt.set()
            release_evt.wait(timeout=2.0)
            return ToolResult(data={"error": "first failed"}, execution_uncertain=True)

        @tool(readonly=False, lock_group="robot", observation_mode="none")
        def second_call(self) -> ToolResult:
            """Should never execute after first_call latches fault."""
            nonlocal second_ran
            second_ran = True
            return ToolResult(data={"ok": True})

    conc_kit = Toolkit(
        memory=None, include_common_tools=False, latch_uncertain_failures=True
    )
    conc_kit.mount(_ConcurrentProvider())
    results_box: list[ToolResult] = []
    t1 = threading.Thread(target=lambda: conc_kit.execute_tool("fail_first", {}))
    t2 = threading.Thread(
        target=lambda: results_box.append(conc_kit.execute_tool("second_call", {}))
    )
    t1.start()
    assert started_evt.wait(timeout=2.0)
    t2.start()
    # Give t2 a moment to queue on the robot lock before releasing t1.
    threading.Event().wait(0.05)
    release_evt.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert second_ran is False
    assert results_box and results_box[0].data["error"] == "episode is no longer usable"
    conc_kit.close()

    # BatchMotionToolProvider propagates execution_uncertain from extra_actions ToolResult.
    class _ExtraAction(BaseModel):
        model_config = ConfigDict(extra="forbid")
        action: Literal["custom_uncertain"]

    extra_adapter = _FakePoseAdapter()
    extra_kit = Toolkit(
        memory=None, include_common_tools=False, latch_uncertain_failures=True
    )
    extra_kit.mount(
        BatchMotionToolProvider(
            arm=extra_adapter,
            gripper=extra_adapter,
            extra_actions=(
                (
                    _ExtraAction,
                    lambda _cmd: ToolResult(
                        data={"status": "error", "error": "extra uncertain"},
                        execution_uncertain=True,
                    ),
                ),
            ),
        )
    )
    extra_res = extra_kit.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "custom_uncertain"},
                {"action": "move_to", "xyz": [0.45, 0.0, 0.2]},
            ]
        },
    )
    assert extra_res.execution_uncertain is True
    assert extra_res.data["executed_count"] == 1
    assert extra_kit.infrastructure_error is not None
    assert extra_kit.infrastructure_error["message"] == "extra uncertain"
    extra_kit.close()


def test_batch_motion_state_fn_semantics_and_arm_spec_contracts() -> None:
    # Explicit terminated/truncated preserved, oracle 'success' stripped from final_state.
    adapter = _FakePoseAdapter()
    kit = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="batch_primitive",
        in_memory=True,
        state_fn=lambda: {
            "pose": {"xyz": [0.45, 0.0, 0.2]},
            "terminated": True,
            "truncated": False,
            "success": False,
        },
        solved_fn=lambda: False,
    )
    res = kit.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}]},
    )
    assert res.data["final_state"]["terminated"] is True
    assert res.data["final_state"]["truncated"] is False
    assert "success" not in res.data["final_state"]
    kit.close()

    # Without solved_fn, episode end reads live success from source.
    adapter2 = _FakePoseAdapter()
    orig_capture = adapter2.capture
    episode_success = False

    def _capture_with_success() -> RobotSnapshot:
        snap = orig_capture()
        return RobotSnapshot(
            step=snap.step,
            proprio=snap.proprio,
            frames=snap.frames,
            terminated=episode_success,
            truncated=False,
            success=episode_success,
        )

    adapter2.capture = _capture_with_success  # type: ignore[method-assign]
    kit2 = build_robot_toolkit(
        source=adapter2,
        arm=adapter2,
        gripper=adapter2,
        cameras=adapter2.cameras,
        preset="batch_primitive",
        in_memory=True,
    )
    orig_gripper = adapter2.set_gripper

    def _solve_on_gripper(
        value: float, *, arm: str = "default", steps: int = 10
    ) -> dict[str, Any]:
        nonlocal episode_success
        out = orig_gripper(value, arm=arm, steps=steps)
        adapter2.done = True
        episode_success = True
        return out

    adapter2.set_gripper = _solve_on_gripper  # type: ignore[method-assign]
    kit2.execute_tool(
        "execute_actions", {"actions": [{"action": "set_gripper", "opening": 0.0}]}
    )
    assert kit2.solved() is True
    kit2.close()

    # Invalid observe camera with cameras=() fails before moving the arm.
    adapter3 = _FakePoseAdapter()
    kit3 = build_robot_toolkit(
        source=adapter3,
        arm=adapter3,
        gripper=adapter3,
        cameras=None,
        preset="batch_primitive",
        in_memory=True,
    )
    start_pos = adapter3.poses["default"][0].copy()
    bad_obs = kit3.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.48, 0.0, 0.2]}],
            "observe": "typo_cam",
        },
    )
    assert "Unknown observe camera" in bad_obs.data["error"]
    assert np.allclose(adapter3.poses["default"][0], start_pos)
    assert kit3.infrastructure_error is None
    kit3.close()

    # ArmSpec contracts: 3-DoF dual arm omits orientation_rpy; 6-DoF BoundedMotionDriver works; yaw_only rejected.
    class _Dual3Dof:
        spec = ArmSpec(arms=("left", "right"), dof_mode="3dof")

        def get_eef_pose(self, arm: str = "left") -> tuple[np.ndarray, None]:
            del arm
            return np.zeros(3), None

        def step_cartesian(
            self,
            delta_xyz: np.ndarray,
            *,
            arm: str = "left",
            gripper: float | None = None,
        ) -> None:
            del delta_xyz, arm, gripper

        def is_done(self) -> bool:
            return False

    dual3 = BatchMotionToolProvider(arm=_Dual3Dof())  # type: ignore[arg-type]
    assert "orientation_rpy" not in str(dual3.tools()[0].input_schema)

    seen_bounded_conv: list[ServoConvergence | None] = []

    class _Bounded6Dof:
        spec = ArmSpec(
            arms=("default",),
            dof_mode="6dof",
            convergence=ServoConvergence(
                settle_pos_speed=0.002,
                settle_rot_speed=0.01,
                stall_steps=6,
            ),
        )

        def get_eef_pose(self, arm: str = "default") -> tuple[np.ndarray, np.ndarray]:
            del arm
            return np.array([0.4, 0.0, 0.2]), np.eye(3)

        def step_cartesian(
            self,
            delta_xyz: np.ndarray,
            *,
            arm: str = "default",
            gripper: float | None = None,
        ) -> None:
            del delta_xyz, arm, gripper

        def execute_move_to(
            self,
            target_xyz: np.ndarray,
            *,
            convergence: ServoConvergence | None = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            del target_xyz
            seen_bounded_conv.append(convergence)
            return {
                "status": "reached",
                "reached": True,
                "steps": 2,
                "distance_m": 0.001,
            }

        def is_done(self) -> bool:
            return False

    b6 = BatchMotionToolProvider(arm=_Bounded6Dof())  # type: ignore[arg-type]
    b6_tool = b6.tools()[0]
    b6_res = b6_tool.handler(
        **b6_tool.validated_kwargs(
            {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}]}
        )
    )
    assert b6_res.data["status"] == "completed"
    assert not b6_res.execution_uncertain
    assert seen_bounded_conv[-1] is not None
    assert seen_bounded_conv[-1].stall_steps == 6
    assert seen_bounded_conv[-1].settle_rot_speed is None
    # Orientation-only move_to (xyz=None) resolves current xyz and forwards ArmSpec.convergence.
    b6_rot = b6_tool.handler(
        **b6_tool.validated_kwargs(
            {"actions": [{"action": "move_to", "orientation_rpy": [0.0, 0.0, 0.5]}]}
        )
    )
    assert b6_rot.data["status"] == "completed"
    assert not b6_rot.execution_uncertain
    assert seen_bounded_conv[-1] is not None
    assert seen_bounded_conv[-1].settle_rot_speed == pytest.approx(0.01)

    # MotionToolProvider orientation-only 6-DoF move_to works with Coordinates mounting frame.
    coords_offset = Coordinates(origin=np.array([0.1, 0.0, 0.0]), rotation=np.eye(3))
    pose_adapter = _FakePoseAdapter()
    mp_rot = MotionToolProvider(arm=pose_adapter, coordinates=lambda: coords_offset)
    rot_only = mp_rot.move_to_6dof(target_rpy=[0.0, 0.0, 0.2]).data
    assert rot_only["reached"] is True
    assert rot_only["frame_version"] == 0
    assert rot_only["final_xyz"][0] == pytest.approx(0.3, abs=0.01)

    class _YawOnly(_Dual3Dof):
        spec = ArmSpec(arms=("default",), dof_mode="yaw_only")

    with pytest.raises(TypeError, match="yaw_only"):
        BatchMotionToolProvider(arm=_YawOnly())  # type: ignore[arg-type]


def test_depth_cameras_display_size_historical_views_extra_providers_and_primary_only() -> (
    None
):
    # 1) CompactPerceptionToolProvider enforces depth_cameras default, schema enum & allowlist.
    adapter = _FakePoseAdapter()
    kit = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=("wrist", "overview"),
        depth_cameras=("overview",),
        sam3_client=_FakeBatchSam3(),
        preset="compact_batch",
        in_memory=True,
    )
    bp_tool = kit.get_tool("back_project")
    assert bp_tool is not None
    assert bp_tool.input_schema["properties"]["camera"]["enum"] == ["overview", None]
    assert "oneOf" in bp_tool.input_schema
    ok = kit.execute_tool("back_project", {"pixel": [8, 8], "step": 0})
    assert "world_xyz" in ok.data and ok.data["camera"] == "overview"
    # Direct camera="wrist" is rejected by bound JSON Schema enum; negative pixel / blank prompt
    # / inverted box are rejected by bound schema; wrist mask_id is rejected at runtime.
    denied_schema = kit.execute_tool(
        "back_project", {"pixel": [8, 8], "camera": "wrist", "step": 0}
    )
    assert denied_schema.is_error
    assert kit.execute_tool("back_project", {"pixel": [-1, 8], "step": 0}).is_error
    assert kit.execute_tool("segment", {"prompt": "   "}).is_error
    assert kit.execute_tool("back_project", {"box": [8, 8, 8, 12], "step": 0}).is_error
    seg_wrist = kit.execute_tool("segment", {"prompt": "cup", "camera": "wrist"})
    denied_mask = kit.execute_tool(
        "back_project", {"mask_id": seg_wrist.data["mask_id"]}
    )
    assert "does not support 3-D back_project" in denied_mask.data["error"]
    # Default CentimetersToolkit(kit) and cameras-only override both preserve depth_cameras enum.
    from rpent.planner.rollout import CentimetersToolkit

    cm_default = CentimetersToolkit(kit)
    cm_cams = CentimetersToolkit(kit, cameras=("wrist", "overview"))
    assert cm_default.get_tool("back_project").input_schema["properties"]["camera"][
        "enum"
    ] == ["overview", None]  # type: ignore[union-attr]
    assert cm_cams.get_tool("back_project").input_schema["properties"]["camera"][
        "enum"
    ] == ["overview", None]  # type: ignore[union-attr]
    assert cm_default.get_tool("segment").input_schema["properties"]["camera"][
        "enum"
    ] == ["wrist", "overview", None]  # type: ignore[union-attr]
    kit.close()

    # 2) PerceptionToolProvider accepts display_size-rounded non-divisible aspect ratios (480x848 -> 290x512).
    class _WideSource(_FakePoseAdapter):
        def capture(self) -> RobotSnapshot:
            rgb = np.zeros((480, 848, 3), dtype=np.uint8)
            depth = np.full((480, 848), 1.0, dtype=np.float32)
            frame = CalibratedFrame(
                camera="primary",
                step=0,
                world_frame_id="sim_world",
                rgb=rgb,
                depth_m=depth,
                intrinsics=np.array(
                    [[500.0, 0.0, 424.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
                ),
                camera_to_world=np.eye(4),
                camera_axes="opencv",
                is_primary=True,
            )
            return RobotSnapshot(step=0, proprio={}, frames={"primary": frame})

    wide = _WideSource()
    kit_wide = build_robot_toolkit(
        source=wide,
        arm=wide,
        gripper=wide,
        cameras=("primary",),
        preset="primitive",
        in_memory=True,
        display_size=512,
    )
    opening = kit_wide.initial_observation()
    assert opening is not None
    assert opening.image_metadata[0].image_shape == (290, 512)
    bp = kit_wide.execute_tool(
        "back_project",
        {
            "camera": "primary",
            "step": 0,
            "selection": {"image_shape": [290, 512], "points_rc": [[100, 100]]},
        },
    )
    assert bp.data.get("status") != "error"
    kit_wide.close()

    # 3) Multi-camera historical view_env_state after single-camera batch step.
    adapter_h = _FakePoseAdapter()
    kit_h = build_robot_toolkit(
        source=adapter_h,
        arm=adapter_h,
        gripper=adapter_h,
        cameras=("overview", "wrist"),
        preset="batch_primitive",
        in_memory=True,
    )
    kit_h.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}],
            "observe": "wrist",
        },
    )
    kit_h.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.48, 0.0, 0.2]}],
            "observe": "none",
        },
    )
    hist_view = kit_h.execute_tool("view_env_state", {"step": 1})
    assert not hist_view.is_error
    assert hist_view.data["cameras"] == ["wrist"]
    assert len(hist_view.images) == 1
    kit_h.close()

    # 4) extra_providers mounts uniformly across presets (including primitive).
    class _ExtraProvider(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("extra.demo")

        @tool(readonly=True, lock_group=None, observation_mode="none")
        def ping_extra(self) -> ToolResult:
            """Return ok."""
            return ToolResult(data={"ok": True})

    adapter_e = _FakePoseAdapter()
    kit_e = build_robot_toolkit(
        source=adapter_e,
        arm=adapter_e,
        gripper=adapter_e,
        cameras=adapter_e.cameras,
        preset="primitive",
        in_memory=True,
        extra_providers=(_ExtraProvider(),),
    )
    assert "ping_extra" in {t.name for t in kit_e.list_tools()}
    kit_e.close()

    # 5) CompactPerceptionToolProvider.view_env preserves is_primary under primary_only.
    class _SecondPrimary(_FakePoseAdapter):
        def capture(self) -> RobotSnapshot:
            snap = super().capture()
            frames = {
                "overview": CalibratedFrame(
                    camera="overview",
                    step=0,
                    world_frame_id="sim_world",
                    rgb=snap.frames["overview"].rgb,
                    world_xyz=snap.frames["overview"].world_xyz,
                    is_primary=False,
                ),
                "wrist": CalibratedFrame(
                    camera="wrist",
                    step=0,
                    world_frame_id="sim_world",
                    rgb=snap.frames["wrist"].rgb,
                    world_xyz=snap.frames["wrist"].world_xyz,
                    is_primary=True,
                ),
            }
            return RobotSnapshot(step=0, proprio=snap.proprio, frames=frames)

    sp = _SecondPrimary()
    kit_p = build_robot_toolkit(
        source=sp,
        arm=sp,
        gripper=sp,
        cameras=("overview", "wrist"),
        preset="compact_batch",
        in_memory=True,
        image_delivery="primary_only",
    )
    init_obs = kit_p.initial_observation()
    view_all = kit_p.execute_tool("view_env", {"camera": "all"})
    assert init_obs is not None
    assert [m.camera for m in init_obs.image_metadata] == ["wrist"]
    assert [m.camera for m in view_all.image_metadata] == ["wrist"]
    # Nested observation.images is reconciled under image_delivery="primary_only",
    # so PerceptionToolGuard only marks the delivered primary camera as seen.
    exec_obs = kit_p.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}], "observe": "all"},
    )
    assert [m.camera for m in exec_obs.image_metadata] == ["wrist"]
    assert [item["camera"] for item in exec_obs.data["observation"]["images"]] == [
        "wrist"
    ]
    import json

    from jsonschema import Draft202012Validator

    from rpent.planner.rollout import PerceptionToolGuard, validate_tool_calls_batch

    p_guard = PerceptionToolGuard(enforce_seen_views=True)
    p_validators = {
        t.name: Draft202012Validator(t.input_schema) for t in kit_p.list_tools()
    }
    p_guard.on_opening(
        json.dumps(init_obs.data),
        [m.camera for m in init_obs.image_metadata],
        p_validators,
        kit_p.parallel_readonly_tools,
        max_parallel_read_calls=2,
    )
    p_guard.on_tool_result(
        "execute_actions", json.dumps(exec_obs.data), is_readonly=False
    )
    assert (1, "wrist") in p_guard.seen_views
    assert (1, "overview") not in p_guard.seen_views
    kit_p.close()

    # 6) Native non-success termination (terminated=True, truncated=False, success=False)
    # without state_fn is preserved instead of flipped to truncated=True.
    fail_term = _FakePoseAdapter()
    orig_capture_ft = fail_term.capture

    def _failed_term_capture() -> RobotSnapshot:
        snap = orig_capture_ft()
        return RobotSnapshot(
            step=snap.step,
            proprio=snap.proprio,
            frames=snap.frames,
            terminated=fail_term.done,
            truncated=False,
            success=False,
        )

    orig_step_ft = fail_term.step_pose

    def _fail_term_step(*args: Any, **kwargs: Any) -> None:
        orig_step_ft(*args, **kwargs)
        fail_term.done = True

    fail_term.capture = _failed_term_capture  # type: ignore[method-assign]
    fail_term.step_pose = _fail_term_step  # type: ignore[method-assign]
    kit_ft = build_robot_toolkit(
        source=fail_term,
        arm=fail_term,
        gripper=fail_term,
        cameras=fail_term.cameras,
        preset="batch_primitive",
        in_memory=True,
    )
    assert "back_project" in kit_ft.parallel_readonly_tools
    ft_guard = PerceptionToolGuard(enforce_seen_views=True)
    ft_validators = {
        t.name: Draft202012Validator(t.input_schema) for t in kit_ft.list_tools()
    }
    ft_guard.on_opening(
        '{"step":0,"images":[{"camera":"overview"}]}',
        ["overview"],
        ft_validators,
        kit_ft.parallel_readonly_tools,
        max_parallel_read_calls=2,
    )
    assert (
        validate_tool_calls_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {
                        "camera": "wrist",
                        "step": 0,
                        "selection": {"image_shape": [24, 32], "points_rc": [[8, 8]]},
                    },
                }
            ],
            ft_validators,
            readonly_tools=kit_ft.parallel_readonly_tools,
            max_parallel_read_calls=2,
            tool_guard=ft_guard,
        )[0]
        == "tool_unseen_view"
    )
    ft_res = kit_ft.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}]},
    )
    assert ft_res.data["final_state"]["terminated"] is True
    assert ft_res.data["final_state"]["truncated"] is False
    ft_status = kit_ft.episode_status()
    assert ft_status is not None
    assert ft_status["terminated"] is True
    assert ft_status["truncated"] is False
    assert ft_status["success"] is False
    kit_ft.close()


def test_gripper_measured_opening_post_end_observe_skip_noop_step_and_disk_lazy_fallback(
    tmp_path: Path,
) -> None:
    # 1) results[i]["opening"] reports measured opening (never the target command).
    adapter = _FakePoseAdapter(gripper_contact=True)

    def _contact_gripper(
        value: float, *, arm: str = "default", steps: int = 10
    ) -> dict[str, Any]:
        del value, arm, steps
        return {
            "status": "partial",
            "reason": "blocked",
            "opening": 0.42,
            "opening_error": 0.42,
            "steps": 6,
        }

    adapter.set_gripper = _contact_gripper  # type: ignore[method-assign]
    kit = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        state_fn=lambda: {"opening": 0.42},
        solved_fn=lambda: False,
    )
    res = kit.execute_tool(
        "execute_actions",
        {"actions": [{"action": "set_gripper", "opening": 0.0}]},
    )
    assert res.data["results"][0]["opening"] == pytest.approx(0.42)
    assert res.data["final_state"]["opening"] == pytest.approx(0.42)

    # No-op move (already at target -> env_steps == 0) does not increment step.
    step_before = res.data["final_state"]["step"]
    cur_pos = adapter.poses["default"][0].tolist()
    noop = kit.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": cur_pos}]},
    )
    assert noop.data["results"][0]["env_steps"] == 0
    assert noop.data["final_state"]["step"] == step_before
    kit.close()

    # 2) Post-termination observe="all" skips rendering so simulators that forbid
    # post-done rendering do not turn a successful episode into infrastructure_error.
    end_adapter = _FakePoseAdapter()
    orig_step_pose = end_adapter.step_pose

    def _solve_on_move(*args: Any, **kwargs: Any) -> None:
        orig_step_pose(*args, **kwargs)
        end_adapter.done = True
        end_adapter.is_solved = True

    def _forbid_post_done_render(camera: str, step: int) -> CalibratedFrame:
        if end_adapter.done:
            raise RuntimeError("simulator closed after episode end")
        return end_adapter.lazy_capture(camera, step)

    end_adapter.step_pose = _solve_on_move  # type: ignore[method-assign]
    kit_end = build_robot_toolkit(
        source=end_adapter,
        arm=end_adapter,
        gripper=end_adapter,
        cameras=end_adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        lazy_capture=_forbid_post_done_render,
        solved_fn=lambda: end_adapter.is_solved,
    )
    end_res = kit_end.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}],
            "observe": "all",
        },
    )
    assert not end_res.execution_uncertain
    assert kit_end.infrastructure_error is None
    assert kit_end.solved() is True
    assert end_res.images == []
    assert "observation" not in end_res.data
    status = kit_end.episode_status()
    assert status is not None and status["success"] is True
    kit_end.close()

    # 3) Disk-backed store falls back to lazy_capture when source.capture() returns empty frames.
    class _StateOnlySource(_FakePoseAdapter):
        def capture(self) -> RobotSnapshot:
            return RobotSnapshot(
                step=0,
                proprio={"opening": 1.0},
                frames={},
                terminated=False,
                truncated=False,
                success=False,
            )

    disk_adapter = _StateOnlySource()
    kit_disk = build_robot_toolkit(
        source=disk_adapter,
        arm=disk_adapter,
        gripper=disk_adapter,
        cameras=("overview", "wrist"),
        preset="batch_primitive",
        in_memory=False,
        state_output_dir=tmp_path / "disk_state_only",
        lazy_capture=disk_adapter.lazy_capture,
        solved_fn=lambda: False,
    )
    disk_res = kit_disk.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}],
            "observe": "wrist",
        },
    )
    assert not disk_res.is_error
    assert len(disk_res.images) == 1
    assert disk_res.image_metadata[0].camera == "wrist"
    kit_disk.close()

    # 4) Zero-step driver errors and already-ended episodes do not record phantom steps
    # or re-probe source.capture() after termination.
    err_adapter = _FakePoseAdapter()
    err_adapter.set_gripper = lambda *a, **kw: {  # type: ignore[method-assign]
        "status": "error",
        "error": "gripper rejected before stepping",
    }
    kit_err = build_robot_toolkit(
        source=err_adapter,
        arm=err_adapter,
        gripper=err_adapter,
        cameras=err_adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        solved_fn=lambda: False,
    )
    zero_err = kit_err.execute_tool(
        "execute_actions", {"actions": [{"action": "set_gripper", "opening": 0.0}]}
    )
    assert zero_err.data["final_state"]["step"] == 0
    assert kit_err.execute_tool("view_env", {"camera": "overview"}).data["step"] == 0
    kit_err.close()

    done_adapter = _FakePoseAdapter()
    capture_calls = 0
    orig_done_capture = done_adapter.capture
    orig_done_step = done_adapter.step_pose

    def _counting_capture() -> RobotSnapshot:
        nonlocal capture_calls
        capture_calls += 1
        snap = orig_done_capture()
        return RobotSnapshot(
            step=snap.step,
            proprio=snap.proprio,
            frames=snap.frames,
            terminated=done_adapter.done,
            truncated=False,
            success=False,
        )

    def _end_on_step(*args: Any, **kwargs: Any) -> None:
        orig_done_step(*args, **kwargs)
        done_adapter.done = True

    done_adapter.capture = _counting_capture  # type: ignore[method-assign]
    done_adapter.step_pose = _end_on_step  # type: ignore[method-assign]
    kit_ended = build_robot_toolkit(
        source=done_adapter,
        arm=done_adapter,
        gripper=done_adapter,
        cameras=done_adapter.cameras,
        preset="batch_primitive",
        in_memory=True,
    )
    first_end = kit_ended.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}]},
    )
    assert first_end.data["final_state"]["step"] == 1
    assert first_end.data["final_state"]["terminated"] is True
    calls_after_end = capture_calls
    second_end = kit_ended.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [0.48, 0.0, 0.2]}]},
    )
    assert second_end.data["final_state"]["step"] == 1
    assert second_end.data["final_state"]["terminated"] is True
    assert capture_calls == calls_after_end
    kit_ended.close()

    # 5) Partial-frame in-memory capture preserves lazy_capture for missing cameras, and
    # _effective_lazy_capture locks concurrent source.capture() calls across readers.
    import threading

    class _PartialFrameSource(_FakePoseAdapter):
        def capture(self) -> RobotSnapshot:
            snap = super().capture()
            return RobotSnapshot(
                step=snap.step,
                proprio=snap.proprio,
                frames={"overview": snap.frames["overview"]},
            )

    partial_src = _PartialFrameSource()
    kit_partial = build_robot_toolkit(
        source=partial_src,
        arm=partial_src,
        gripper=partial_src,
        cameras=("overview", "wrist"),
        preset="primitive",
        in_memory=True,
        lazy_capture=partial_src.lazy_capture,
    )
    init_partial = kit_partial.initial_observation()
    assert init_partial is not None
    assert {m.camera for m in init_partial.image_metadata} == {"overview", "wrist"}
    kit_partial.close()

    race_src = _FakePoseAdapter()
    src_capture_count = 0
    orig_race_capture = race_src.capture

    def _slow_capture() -> RobotSnapshot:
        nonlocal src_capture_count
        threading.Event().wait(0.03)
        src_capture_count += 1
        return orig_race_capture()

    race_src.capture = _slow_capture  # type: ignore[method-assign]
    race_store = InMemoryObservationStore(cameras=("overview", "wrist"))
    race_obs = ObservationToolProvider(
        source=race_src, store=race_store, cameras=("overview", "wrist")
    )
    race_obs.record_lazy_state(RobotSnapshot(step=0, proprio={}, frames={}))
    out_frames: list[CalibratedFrame] = []
    threads = [
        threading.Thread(
            target=lambda c=cam: out_frames.append(
                race_store.get_observation(camera=c, step=0)
            )
        )
        for cam in ("overview", "wrist")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)
    assert len(out_frames) == 2
    assert src_capture_count == 1


def test_f19_f20_f21_batch_fault_budget_cameras_none_and_disk_step_events(
    tmp_path: Path,
) -> None:
    import threading

    from rpent.dashboard.events import StepRecordEvent

    # F19: Queued readonly batch under partial budget admission (admitted < len)
    # and zero admission (admitted == 0) still returns 1 result per call when a
    # concurrent exclusive call latches infrastructure_error before lease handoff.
    for exhaust_remaining_budget in (False, True):
        adapter = _FakePoseAdapter()
        started = threading.Event()
        release = threading.Event()

        def _blocking_fault_step(*args: Any, **kwargs: Any) -> None:
            del args, kwargs
            started.set()
            release.wait(timeout=2.0)
            raise RuntimeError("boom during queued batch")

        adapter.step_pose = _blocking_fault_step  # type: ignore[method-assign]
        kit_f19 = build_robot_toolkit(
            source=adapter,
            arm=adapter,
            gripper=adapter,
            cameras=adapter.cameras,
            preset="compact_batch",
            in_memory=True,
            sam3_client=_FakeBatchSam3(),
        )
        kit_f19.set_tool_budget(2)
        batch_out: list[Any] = []

        def _run_fault() -> None:
            kit_f19.execute_tool(
                "execute_actions",
                {"actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}]},
            )

        def _run_batch() -> None:
            batch_out.extend(
                kit_f19.execute_readonly_batch(
                    [
                        ("segment", {"prompt": "a", "camera": "overview"}),
                        ("segment", {"prompt": "b", "camera": "overview"}),
                        ("segment", {"prompt": "c", "camera": "overview"}),
                    ]
                )
            )

        t_fault = threading.Thread(target=_run_fault)
        t_fault.start()
        assert started.wait(timeout=2.0)
        t_batch = threading.Thread(target=_run_batch)
        t_batch.start()
        # Wait until the batch is queued behind the active exclusive call.
        deadline = threading.Event()
        for _ in range(40):
            with kit_f19._scheduler.condition:
                if kit_f19._scheduler.pending:
                    break
            deadline.wait(0.01)
        if exhaust_remaining_budget:
            with kit_f19._scheduler.condition:
                kit_f19._scheduler.calls = 2
        release.set()
        t_fault.join(timeout=2.0)
        t_batch.join(timeout=2.0)
        assert len(batch_out) == 3
        assert all(
            r.data.get("error") == "episode is no longer usable"
            and r.execution_uncertain is True
            for r in batch_out
        )
        kit_f19.close()

    # F20: batch_primitive + in_memory=True with cameras=None discovers cameras,
    # validates observe pre-action, and returns images on observe='all' & view_env_state().
    cam_adapter = _FakePoseAdapter()
    kit_f20 = build_robot_toolkit(
        source=cam_adapter,
        arm=cam_adapter,
        gripper=cam_adapter,
        cameras=None,
        preset="batch_primitive",
        in_memory=True,
    )
    bad_obs = kit_f20.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}],
            "observe": "missing_cam",
        },
    )
    assert "Unknown observe camera" in bad_obs.data["error"]
    assert np.allclose(cam_adapter.poses["default"][0], [0.4, 0.0, 0.25])

    with_obs = kit_f20.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.45, 0.0, 0.2]}],
            "observe": "all",
        },
    )
    assert {m.camera for m in with_obs.image_metadata} == {"overview", "wrist"}

    lazy_move = kit_f20.execute_tool(
        "execute_actions",
        {
            "actions": [{"action": "move_to", "xyz": [0.48, 0.0, 0.2]}],
            "observe": "none",
        },
    )
    assert not lazy_move.images
    viewed = kit_f20.execute_tool("view_env_state", {})
    assert {m.camera for m in viewed.image_metadata} == {"overview", "wrist"}
    kit_f20.close()

    # Fallback when cameras=None and no cameras were seen before a lazy step 0.
    cold_src = _FakePoseAdapter()
    cold_store = InMemoryObservationStore()
    cold_obs = ObservationToolProvider(source=cold_src, store=cold_store, cameras=None)
    cold_obs.record_lazy_state(RobotSnapshot(step=0, proprio={}, frames={}))
    cold_view = cold_obs.view_env_state()
    assert {m.camera for m in cold_view.image_metadata} == {"overview", "wrist"}
    assert cold_obs.known_cameras() == ("overview", "wrist")

    # F21: Disk-backed execute_actions populates command/result/elapsed_s in EnvState
    # and publishes Dashboard StepRecordEvent for every newly recorded step.
    class _EventCollector:
        def __init__(self) -> None:
            self.step_events: list[StepRecordEvent] = []

        def emit(self, event: Any) -> None:
            if isinstance(event, StepRecordEvent):
                self.step_events.append(event)

    sink = _EventCollector()
    disk_adapter = _FakePoseAdapter()
    kit_f21 = build_robot_toolkit(
        source=disk_adapter,
        arm=disk_adapter,
        gripper=disk_adapter,
        cameras=disk_adapter.cameras,
        preset="batch_primitive",
        in_memory=False,
        state_output_dir=tmp_path / "f21_disk",
        dashboard_events=sink,
    )
    res_f21 = kit_f21.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "move_to", "xyz": [0.45, 0.0, 0.2]},
                {"action": "set_gripper", "opening": 0.1},
            ],
            "observe": "none",
        },
    )
    assert res_f21.data["status"] == "completed"
    records = kit_f21.state.records()
    assert [r.step_idx for r in records] == [0, 1, 2]
    assert records[1].command is not None
    assert records[1].command["action"] == "move_to"
    assert records[1].result is not None
    assert records[1].result["status"] == "reached"
    assert records[1].elapsed_s is not None and records[1].elapsed_s >= 0.0
    assert records[2].command == {"action": "set_gripper", "opening": 0.1}
    assert records[2].result is not None
    assert records[2].result["status"] == "reached"
    assert [ev.record.step_idx for ev in sink.step_events] == [0, 1, 2]
    assert sink.step_events[1].record.command == records[1].command
    assert sink.step_events[2].record.command == records[2].command
    kit_f21.close()
