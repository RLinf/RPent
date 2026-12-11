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

"""Single-Franka observation and grounding tools for the stateless planner."""

from typing import Any, Literal

import numpy as np

from robots.franka.flash.common import localize, tcp_pose, vector
from robots.franka.runtime_config import get_robot_config_path, load_mapping
from robots.franka.toolkit import FrankaToolkit
from robots.franka.tools import view_env_state
from rpent.session import StepRecord
from rpent.tools import ToolResult, tool


class StatelessFrankaToolkit(FrankaToolkit):
    """Bind Lento turn boundaries to RPent step records and environment RPC."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        task_requirements: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._task_requirements = task_requirements or {}
        runtime = dict(runtime_kwargs)
        self._selector = runtime.pop("stateless_grounder")
        self._workspace = load_mapping(get_robot_config_path())["workspace"]
        super().__init__(runtime_kwargs=runtime, **kwargs)

    def _register_tools(self) -> None:
        super()._register_tools()
        self.add_tool(self.set_gripper)
        self.add_tool(self.move_pose)
        self.add_tool(self.observe)
        self.add_tool(self.data_state)
        if self._selector is not None:
            self.add_tool(self.ground)

    def snapshot_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Return cached RGB views for asynchronous action monitoring."""
        snapshot = view_env_state(state=self.state)
        return snapshot.data["images"], snapshot.images

    def _turn_state(self, record: StepRecord) -> dict[str, Any]:
        pose = tcp_pose(record.state, "franka")
        opened = record.state["raw_base_state"].get("gripper_open")
        receipt = record.result or {}
        return {
            "task": self._primitives.task_description,
            **self._task_requirements,
            "step_idx": record.step_idx,
            "observation_id": str(record.step_idx),
            "robot": {
                "eef_position_world_m": pose[:3].tolist(),
                "eef_quaternion_xyzw": pose[3:].tolist(),
                "gripper_open": None if opened is None else bool(opened),
            },
            "command": record.command,
            "result": {
                key: receipt[key]
                for key in ("ok", "error", "aborted", "final_error_m")
                if key in receipt
            },
        }

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Read the last completed observation with its global and wrist views."""
        record = self.state.get()
        snapshot = view_env_state(record.step_idx, state=self.state)
        metadata, images = snapshot.data["images"], snapshot.images
        if not images:
            raise RuntimeError(
                f"Franka step {record.step_idx} contains no camera images"
            )
        return ToolResult(
            data={"state": self._turn_state(record), "images": metadata}, images=images
        )

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read the current recorded step including measured TCP pose and last action result."""
        return ToolResult(data=self._turn_state(self.state.get()))

    @tool(readonly=True)
    def ground(
        self, query: str, camera: Literal["agentview", "wrist"] = "agentview"
    ) -> ToolResult:
        """Locate a visible object using calibrated depth. Return base-frame XYZ in metres."""
        if not query.strip():
            raise ValueError("ground requires a nonempty query")
        step = self.state.get().step_idx
        xyz = localize(
            self.state,
            "franka",
            {
                "camera": "third_person" if camera == "agentview" else camera,
                "phrase": query,
            },
            self._selector,
            step=step,
        )
        return ToolResult(
            data={
                "world_xyz": xyz.tolist(),
                "frame": "base",
                "units": "m",
                "camera": camera,
                "step_idx": step,
            }
        )

    @tool
    def set_gripper(self, open: bool) -> ToolResult:
        """Open or close the gripper and wait for measured open/closed feedback."""
        action = (
            self._primitives.open_gripper if open else self._primitives.close_gripper
        )
        result = action()
        if result.data.get("ok") is not True:
            result.data.setdefault("error", "Franka did not confirm gripper arrival")
        return result

    @tool
    def move_pose(self, position_xyz: list[float]) -> ToolResult:
        """Translate the TCP to absolute base-frame XYZ in metres, preserving orientation."""
        target = vector(position_xyz)
        lower = vector(self._workspace["ee_pose_limit_min"][:3])
        upper = vector(self._workspace["ee_pose_limit_max"][:3])
        if np.any(target < lower) or np.any(target > upper):
            raise ValueError("target is outside the configured arm workspace")
        pose = tcp_pose(self._primitives.env.get_robot_state(), "franka")
        result = self._primitives.move_delta((target - pose[:3]).tolist())
        if result.data.get("ok") is not True:
            result.data.setdefault("error", "Franka did not confirm target arrival")
        return result

    def refresh_observation_for_replan(self) -> bool:
        """Capture the scene after a planning interruption."""
        self.refresh_observation()
        return True
