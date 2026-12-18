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
