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


"""Absolute TCP control of an indexed MetaWorld task."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from components.sim.metaworld.indexed import CAMERAS, IndexedScene, check_trial
from components.tools.r1 import geometry
from components.tools.r1.actions import ActionBatch, GripperAction, Vector3
from components.tools.r1.geometry import Coordinates, grasp_axes
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from rpent.r1.scene import SceneCache, resolve_render_quality, scene_calibration
from rpent.tools import ToolResult, tool


class PositionMoveAction(BaseModel):
    """Translate the TCP with a fixed wrist orientation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_to"]
    xyz: Vector3 = Field(
        description="Absolute grasp TCP xyz in the selected general frame, metres."
    )
    orientation_rpy: None = Field(
        default=None,
        description="Fixed wrist orientation; omit or pass null.",
    )


PositionAction = Annotated[
    PositionMoveAction | GripperAction, Field(discriminator="action")
]


class PositionActionBatch(ActionBatch):
    argument_hint = (
        "Use move_to with xyz only (fixed wrist orientation) or "
        "set_gripper with opening 0..1 in execute_actions; optional "
        "observe must be none, all, or a declared camera."
    )

    @tool
    def execute_actions(
        self,
        actions: Annotated[list[PositionAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to/set_gripper actions strictly in list order. The entire list is validated before any movement. Each item finishes and is measured before the next begins. Stop immediately on native success, truncation, error, motion partial or gripper timeout; set_gripper contact partial (blocked/opening_differs/binary_gripper) is recorded and continues to the next item (e.g. lifting). Returns compact per-item outcomes, executed_count, zero-based stopped_at, stop_reason and final_state. Set observe to a camera name or "all" to capture RGB immediately after the batch, or use view_env without moving. Example: {"actions":[{"action":"move_to","xyz":[0.1,0,0.3]},{"action":"set_gripper","opening":0}],"observe":"gripperPOV"}.

        Args:
            actions: Ordered list, at most the configured K; each item is move_to with xyz only (fixed wrist orientation) or set_gripper with opening from 0 to 1. The list contains only physical actions.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)


class MetaWorldPrimitives(RecordedPerception):
    """Position-only Sawyer control in episode coordinates."""

    action_batch = PositionActionBatch
    cameras = CAMERAS

    def episode_options(self):
        return {"include_orientation_cheatsheet": False}

    private_state_fields = ("finger_gap_m",)

    def __init__(self, *, max_episode_steps: int | None = None, **kwargs):
        env = kwargs.get("env")
        resolved = (
            int(max_episode_steps)
            if max_episode_steps is not None
            else int(getattr(env, "max_episode_steps", 10000))
        )
        super().__init__(max_episode_steps=resolved, **kwargs)
        with scene_calibration("MetaWorld"):
            control = self.env.calibration()
            self.coordinates = Coordinates.from_control(control)
            self.tool_rotation = grasp_axes(
                control["jaw_slide_axes_site"][0], control["wrist_to_site_in_site"]
            )

    def native_success(self):
        return self._success

    def _update_state(self, state):
        self.env_steps = int(state["env_steps"])
        self._success |= bool(state["terminated"])

    def jaw_mm(self) -> float:
        return self.env.state()["jaw_mm"]

    def robot_state(self):
        state = self.env.state()
        self._update_state(state)
        tcp = self.coordinates.points(state["tcp_world"])
        hand_rotation = np.asarray(state["hand_rotation"], dtype=np.float64)
        orientation = self.coordinates.orientation(hand_rotation @ self.tool_rotation)
        return {
            "pose": {
                "xyz": [round(float(v), 4) for v in tcp],
                "orientation_rpy": geometry.rpy_of(orientation),
            },
            "opening": round(float(state["opening"]), 3),
            "finger_gap_m": round(float(state["finger_gap_m"]), 5),
            "env_steps": self.env_steps,
        }

    def capture(self, camera):
        frame = self.env.frame(camera)
        rgb, depth = frame.pop("rgb"), frame.pop("depth_m")
        return (
            rgb,
            np.asarray(depth, dtype=np.float32),
            {
                **frame,
                "raw_point_map_frame": "sim_world",
                "raw_point_map_unit": "m",
                "tool_rotation_to_native": self.tool_rotation.tolist(),
            },
        )

    def _action_result(self, state, partial_reason, *, start_steps: int = 0):
        self._update_state(state)
        data = {
            "status": state["status"],
            "env_steps": max(0, self.env_steps - start_steps),
        }
        for key in ("position_error_m", "opening_error"):
            if key in state:
                data[key] = state[key]
        if state["status"] != "reached":
            data["reason"] = state.get("reason") or (
                self._ended_reason() if self.ended else partial_reason
            )
        return ToolResult(data=data)

    def move_to(self, xyz: list[float]) -> ToolResult:
        """Move the finger-pad midpoint to an absolute xyz target."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        start_steps = self.env_steps
        state = self.env.move_to(
            self.coordinates.world_position(xyz), self._check_cancelled
        )
        return self._action_result(state, "max_steps", start_steps=start_steps)

    def set_gripper(self, opening: float) -> ToolResult:
        """Servo the gripper to a normalized opening."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        start_steps = self.env_steps
        state = self.env.set_gripper(opening, self._check_cancelled)
        return self._action_result(state, "blocked", start_steps=start_steps)


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    max_episode_steps: int = 10000,
    cache: SceneCache | None = None,
    render_quality: str | None = None,
    **options: Any,
) -> Iterator[R1Toolkit]:
    """Select an exact MT1 initial state. Reuse the renderer only for the same task."""
    name = task["task_name"]
    index = task.get("seed", task.get("task_index", task.get("init_state_id", 0)))

    # MT1 builds the set of 50 initial states. The task index selects one.
    mt1_seed = task.get("mt1_seed", 0)
    check_trial(name, index, max_episode_steps, mt1_seed)

    render_quality = resolve_render_quality(render_quality)

    def create():
        return IndexedScene(
            name,
            index,
            max_episode_steps,
            render_quality=render_quality,
            mt1_seed=mt1_seed,
        )

    def reset(scene):
        scene.reset_episode(index, max_episode_steps, mt1_seed=mt1_seed)

    key = (name, render_quality)
    with (
        cache.use(key, create, reset=reset)
        if cache is not None
        else closing(create()) as scene
    ):
        if task.get("task_language"):
            scene.task_language = task["task_language"]
        with bind_episode(
            MetaWorldPrimitives,
            scene,
            Path(__file__).parent / "prompts/r1.md",
            init_state_id=index,
            max_episode_steps=max_episode_steps,
            cache=cache,
            **options,
        ) as toolkit:
            yield toolkit
