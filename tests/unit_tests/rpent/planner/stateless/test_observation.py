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

"""Unit tests for stateless observation extraction and collection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rpent.planner.stateless.observation import collect_observation, extract_observation
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool

from .conftest import TINY_PNG, DummyRobotToolkit, make_policy_tools


def test_extract_observation_labels_caps_and_no_images() -> None:
    res = ToolResult(
        data={
            "state": {"x": 1, "images": ["stripped"]},
            "images": [{"camera": "front", "robot_camera": "cam0"}, {"label": "Wrist"}],
        },
        images=[TINY_PNG, TINY_PNG],
    )
    state, imgs, step = extract_observation(res, no_images=False)
    assert state == {"x": 1}
    assert step is None
    assert len(imgs) == 2
    assert "front (cam0)" in imgs[0].label
    assert imgs[1].label.startswith("Wrist ")

    _, imgs_off, _ = extract_observation(res, no_images=True)
    assert imgs_off == []

    _, imgs_capped, _ = extract_observation(res, no_images=False, max_images=1)
    assert len(imgs_capped) == 1

    # camera_images fallback when images metadata list is absent.
    res_cam = ToolResult(
        data={"camera_images": {"left": "a.png", "right": "b.png"}},
        images=[TINY_PNG, TINY_PNG],
    )
    _, cam_imgs, _ = extract_observation(res_cam, no_images=False)
    assert "left" in cam_imgs[0].label and "right" in cam_imgs[1].label


def test_collect_observation_live_observe_native_finish_and_cancel(
    unsandboxed_worker: Path,
) -> None:
    # 1. Normal observe tool.
    robot = DummyRobotToolkit(with_observe=True)
    tools = make_policy_tools(unsandboxed_worker / "ok", robot)
    try:
        snap = collect_observation(tools, no_images=False)
        assert not snap.is_error and not snap.cancelled
        assert snap.state == {"pos": 0, "step": 0}
        assert len(snap.images) == 1 and "front" in snap.images[0].label
        assert robot.observe_calls == 1
        assert tools.tool_calls_used == 0
    finally:
        tools.close()

    # 2. Native finish surfaced by observe.
    fin_robot = DummyRobotToolkit(
        observe_hook=lambda: ToolResult(
            data={"_finish": True, "status": "success", "summary": "solved"}
        )
    )
    fin_tools = make_policy_tools(unsandboxed_worker / "fin", fin_robot)
    try:
        snap = collect_observation(fin_tools)
        assert snap.native_finish is not None
        assert snap.native_stop_reason == "native_task_success"
    finally:
        fin_tools.close()

    # 3. Cancelled observe tool.
    cancel_robot = DummyRobotToolkit(
        observe_hook=lambda: ToolResult(
            data={"error": "interrupted", "code": "tool_cancelled", "interrupted": True}
        )
    )
    cancel_tools = make_policy_tools(unsandboxed_worker / "cancel", cancel_robot)
    try:
        snap = collect_observation(cancel_tools)
        assert snap.cancelled is True
    finally:
        cancel_tools.close()


def test_collect_observation_falls_back_to_env_state_artifacts(
    unsandboxed_worker: Path,
) -> None:
    state = EnvState(unsandboxed_worker / "state")
    with state.record_step(state={"joints": [0.1, 0.2]}):
        state.save("wrist.png", np.zeros((2, 2, 3), dtype=np.uint8))

    robot = DummyRobotToolkit(state=state, with_observe=False)
    tools = make_policy_tools(unsandboxed_worker / "fallback", robot)
    try:
        snap = collect_observation(tools, no_images=False)
        assert snap.step_index == 0
        assert snap.state is not None and snap.state["state"]["joints"] == [0.1, 0.2]
        assert len(snap.images) == 1 and "wrist" in snap.images[0].label
    finally:
        tools.close()

    # No env_state and no observe tool -> informative placeholder snapshot.
    empty_robot = DummyRobotToolkit(state=None, with_observe=False)
    empty_tools = make_policy_tools(unsandboxed_worker / "empty", empty_robot)
    try:
        snap = collect_observation(empty_tools)
        assert snap.state is None and "No environment state" in snap.text
    finally:
        empty_tools.close()

    # Empty EnvState with readonly view_env_state skips calling view_env_state.
    blank_state = EnvState(unsandboxed_worker / "blank_state")

    class _ErrorOnEmptyViewRobot(DummyRobotToolkit):
        def __init__(self) -> None:
            self.view_called = False
            super().__init__(
                state=blank_state, with_observe=False, with_view_env_state=True
            )

        @tool(readonly=True)
        def view_env_state(self) -> ToolResult:
            """Return an error when EnvState is empty."""
            self.view_called = True
            return ToolResult(is_error=True, text="no recorded step")

    blank_robot = _ErrorOnEmptyViewRobot()
    blank_tools = make_policy_tools(unsandboxed_worker / "blank_view", blank_robot)
    try:
        assert blank_tools.has_readonly_underlying_tool("view_env_state")
        snap = collect_observation(blank_tools)
        assert not snap.is_error
        assert blank_robot.view_called is False
        assert snap.state is None and "No observation steps recorded" in snap.text
    finally:
        blank_tools.close()


def test_collect_observation_skips_non_readonly_observe(
    unsandboxed_worker: Path,
) -> None:
    """Non-readonly ``observe`` (as on dual_franka) is not called on host and stays on ``robo``."""
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.tools.toolkit import Toolkit

    state = EnvState(unsandboxed_worker / "non_ro_state")
    with state.record_step(state={"pose": [1, 2, 3]}):
        pass

    class _NonReadonlyObserveToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(), state=state, memory=None
            )
            self.observe_called = False
            self.add_tool(self.observe)

        @tool
        def observe(self) -> ToolResult:
            """Non-readonly observe tool."""
            self.observe_called = True
            return ToolResult(data={"pose": [9, 9, 9]})

    robot = _NonReadonlyObserveToolkit()
    tools = make_policy_tools(unsandboxed_worker / "non_ro", robot)
    try:
        assert "observe" in {t.name for t in tools.robot_tools()}
        snap = collect_observation(tools, no_images=True)
        assert robot.observe_called is False
        assert snap.state is not None and snap.state["state"]["pose"] == [1, 2, 3]
    finally:
        tools.close()


def test_legacy_step_and_camera_survive_filtering(tmp_path: Path) -> None:
    state = EnvState(tmp_path)
    for _ in range(2):
        with state.record_step(state={}):
            pass
    result = ToolResult(
        data={"step_idx": 0, "images": ["empty", "large", "wrist", "last"]},
        images=[b"", TINY_PNG * 2, TINY_PNG, b"x"],
    )
    _, images, step = extract_observation(
        result,
        no_images=False,
        env_state=state,
        max_images=1,
        max_total_image_bytes=len(TINY_PNG),
    )
    assert step == 0
    assert len(images) == 1 and images[0].data is TINY_PNG
    assert images[0].metadata.camera == "wrist"
    assert images[0].metadata.step == 0
    assert images[0].metadata.image_shape == (1, 1)


def test_ambiguous_legacy_labels_do_not_shift_to_another_camera() -> None:
    result = ToolResult(data={"images": ["head", "wrist"]}, images=[TINY_PNG])
    _, images, _ = extract_observation(result, no_images=False)
    assert "camera_0" in images[0].label and "head" not in images[0].label


def test_recorded_views_reach_planner_without_positional_labels(
    unsandboxed_worker: Path,
) -> None:
    from robots.libero import tools as libero
    from robots.robocasa import tools as robocasa
    from robots.robotwin import tools as robotwin

    for module, camera, artifact, world, depth, meta_name in (
        (
            libero,
            "wrist",
            "wrist_high.png",
            None,
            "wrist_depth_high.npy",
            "wrist_metadata_high.json",
        ),
        (robocasa, "navview", "navview.png", None, "navview_depth.npy", None),
        (
            robotwin,
            "right_wrist",
            "right_wrist_rgb.png",
            None,
            "right_wrist_depth.npy",
            None,
        ),
    ):
        state = EnvState(unsandboxed_worker / camera)
        with state.record_step(state={}):
            state.save(artifact, np.zeros((3, 7, 3), np.uint8))
            if world is not None:
                state.save(world, np.ones((3, 7, 3)))
            if depth is not None:
                state.save(depth, np.ones((3, 7), np.float32))
            if meta_name is not None:
                state.save(
                    meta_name,
                    {
                        "height": 3,
                        "width": 7,
                        "intrinsic_K": np.eye(3).tolist(),
                        "extrinsic_cam2world": np.eye(4).tolist(),
                    },
                )
        with state.record_step(state={}):
            pass
        result = module.view_env_state(0, state=state)
        robot = DummyRobotToolkit(state=state, observe_hook=lambda: result)
        tools = make_policy_tools(unsandboxed_worker / camera, robot)
        try:
            snapshot = collect_observation(tools)
            assert snapshot.step_index == 0
            (image,) = snapshot.images
            assert camera in image.label and "row,col" in image.label
            assert image.data is result.images[0] and image.media_type == "image/png"
            meta = image.metadata
            assert (meta.camera, meta.step, meta.image_shape) == (camera, 0, (3, 7))
            assert (meta.artifact, meta.world_artifact) == (artifact, world)
            assert meta.pixel_order == "row_col"
            assert collect_observation(tools, no_images=True).images == ()
        finally:
            tools.close()


def test_recorded_image_depth_and_pixel_order(tmp_path: Path) -> None:
    from rpent.tools.observation import recorded_image

    state = EnvState(tmp_path)
    with state.record_step(state={}) as step:
        state.save("wrist_depth.npy", np.ones((2, 2), np.float32), step=step)
    record = state.get(step)

    _, with_depth = recorded_image(
        TINY_PNG, record, "wrist", "wrist.png", depth="wrist_depth.npy"
    )
    assert with_depth.world_artifact is None
    assert with_depth.pixel_order == "row_col"

    _, explicit_xy = recorded_image(
        TINY_PNG,
        record,
        "wrist",
        "wrist.png",
        depth="wrist_depth.npy",
        pixel_order="xy",
    )
    assert explicit_xy.pixel_order == "xy"

    _, missing_depth = recorded_image(
        TINY_PNG, record, "wrist", "wrist.png", depth="missing_depth.npy"
    )
    assert missing_depth.pixel_order is None


def test_code_cell_preserves_latest_image_identity(
    unsandboxed_worker: Path, monkeypatch
) -> None:
    from rpent.code_policy.toolkit import CodePolicyTools

    result = ToolResult(
        data={"step": 4, "images": ["right", "left"]},
        images=[TINY_PNG, b"\xff\xd8\xffjpeg"],
    )
    robot = DummyRobotToolkit(observe_hook=lambda: result)
    tools = CodePolicyTools(robot, output_dir=unsandboxed_worker)
    try:
        cell = tools.execute_tool("python", {"code": "robo.observe()"})
        assert cell.images == result.images
        _, images, step = extract_observation(cell, no_images=False)
        assert step == 4
        assert [im.metadata.camera for im in images] == ["right", "left"]
        assert images[1].media_type == "image/jpeg"
        monkeypatch.setattr("rpent.code_policy.toolkit.MAX_IMAGE_BYTES", len(TINY_PNG))
        capped = tools.execute_tool("python", {"code": "robo.observe()"})
        assert capped.images == [TINY_PNG]
        assert capped.image_metadata == (images[0].metadata,)
    finally:
        tools.close()


def test_no_images_disables_artifact_fallback(unsandboxed_worker: Path) -> None:
    state = EnvState(unsandboxed_worker / "state")
    with state.record_step(state={}):
        state.save("head.png", np.zeros((2, 3, 3), np.uint8))
    robot = DummyRobotToolkit(state=state, with_observe=False)
    tools = make_policy_tools(unsandboxed_worker, robot, include_images=False)
    try:
        assert collect_observation(tools).images == ()
    finally:
        tools.close()


def test_legacy_images_never_fabricate_xy_pixel_order_and_keep_explicit_labels():
    from rpent.planner.utils.http_mcp_server import mcp_result

    legacy = ToolResult(
        data={"step_idx": 0, "images": ["d455", {"label": "Wrist"}]},
        images=[TINY_PNG, TINY_PNG],
    )
    pairs = list(legacy.iter_images())
    assert [meta.pixel_order for _, meta in pairs] == [None, None]
    assert all("pixel_xy" not in meta.label for _, meta in pairs)
    assert pairs[1][1].has_label is True
    blocks = mcp_result(legacy)["content"]
    texts = [b["text"] for b in blocks if b["type"] == "text"]
    assert any("d455" in t and "pixel_xy" not in t for t in texts)
    assert any(t.startswith("Wrist ") for t in texts)

    unlabeled = ToolResult(data={"ok": True}, images=[TINY_PNG])
    assert mcp_result(unlabeled)["content"][0]["type"] == "text"
    assert len(mcp_result(unlabeled)["content"]) == 2
