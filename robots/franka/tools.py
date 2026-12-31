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

"""Franka planner tools, primitives, and canonical state capture."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rpent.session import EnvState, StepRecord
from rpent.tools import Tool, ToolResult, tool
from rpent.tools.media import recorded_image
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ActionModelRunResult,
)
from rpent.tools.robot.capabilities import (
    ActionModelDriver,
    ChunkOutcome,
    EpisodeState,
)


def coerce_vec3(value: Sequence[float], *, name: str) -> np.ndarray:
    """Return a finite float32 three-vector or raise a useful error."""
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (3,):
        raise ValueError(f"{name} must contain exactly 3 values, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def resolve_gripper_open(
    *, open: bool | None = None, mode: Literal["open", "close"] | None = None
) -> bool:
    """Resolve the boolean and named forms of a gripper command."""
    if open is not None and not isinstance(open, bool):
        raise ValueError(f"open must be a boolean, got {open!r}")
    if mode is not None and mode not in ("open", "close"):
        raise ValueError(f"mode must be 'open' or 'close', got {mode!r}")
    if open is None and mode is None:
        raise ValueError("set_gripper requires either open or mode")
    if open is not None and mode is not None and open != (mode == "open"):
        raise ValueError("open and mode disagree")
    return open if open is not None else mode == "open"


class _GripperArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    open: bool | None = None
    mode: Literal["open", "close"] | None = None

    @model_validator(mode="after")
    def validate_target(self) -> _GripperArgs:
        """Reject ambiguous targets before the toolkit schedules an action."""
        resolve_gripper_open(open=self.open, mode=self.mode)
        return self


class _VlaGraspArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        """Reject empty or whitespace-only grasp prompts."""
        if not value.strip():
            raise ValueError("prompt must be non-empty")
        return value


class FrankaActionModelDriver:
    """ActionModelDriver adapter over a remote single-arm Franka environment."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self._next_obs: dict[str, Any] | None = None
        self._last_chunk: dict[str, Any] | None = None
        self._terminated = False
        self._truncated = False

    @property
    def last_chunk(self) -> dict[str, Any] | None:
        """Return the raw result dict from the most recent chunk step."""
        return self._last_chunk

    def reset_rollout(self) -> None:
        """Clear cached observation, chunk result, and termination flags."""
        self._next_obs = None
        self._last_chunk = None
        self._terminated = False
        self._truncated = False

    def get_policy_observation(self) -> dict[str, Any]:
        """Return cached next observation if available, else fetch from env."""
        if self._next_obs is not None:
            obs = dict(self._next_obs)
            self._next_obs = None
            return obs
        return dict(self.env.get_observation())

    def execute_action_chunk(self, actions: Sequence[Any] | np.ndarray) -> ChunkOutcome:
        """Execute one predicted action chunk on the Franka environment."""
        result = self.env.chunk_step(actions)
        self._last_chunk = result
        self._terminated = bool(result.get("terminated", False))
        self._truncated = bool(result.get("truncated", False))
        # Reuse the obs chunk_step already returned instead of re-fetching it.
        next_obs = result.get("observation")
        self._next_obs = dict(next_obs) if isinstance(next_obs, dict) else None
        steps_executed = len(actions) if hasattr(actions, "__len__") else 1
        return ChunkOutcome(
            steps_executed=steps_executed,
            terminated=self._terminated,
            truncated=self._truncated,
        )

    def episode_state(self) -> EpisodeState:
        """Return the current termination and truncation flags."""
        return EpisodeState(
            terminated=self._terminated,
            truncated=self._truncated,
        )


class _FrankaActionModelProvider(ActionModelProvider):
    """ActionModelProvider that clears cached rollout state before each call."""

    def __init__(self, *, driver: FrankaActionModelDriver, **kwargs: Any) -> None:
        super().__init__(driver=driver, **kwargs)
        self._franka_driver = driver

    def tools(self) -> tuple[Tool, ...]:
        (tool_def,) = super().tools()

        def _dispatch_with_reset(**kwargs: Any) -> ToolResult:
            prompt = kwargs.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt must be non-empty")
            self._franka_driver.reset_rollout()
            return tool_def.handler(**kwargs)

        return (tool_def.with_handler(_dispatch_with_reset),)


class FrankaPrimitives:
    """Safe agent-facing operations over a remote Franka environment."""

    def __init__(
        self,
        *,
        env: Any,
        model: Any | None = None,
        task_description: str,
        check_cancelled: Callable[[], None],
    ) -> None:
        self.env = env
        self.model = model
        self.task_description = task_description
        self._check_cancelled = check_cancelled
        self._vla_driver = FrankaActionModelDriver(env)

    def reset(self) -> dict[str, Any]:
        self._vla_driver.reset_rollout()
        return self.env.reset()

    @tool
    def move_delta(
        self, delta_xyz: Annotated[list[float], Field(min_length=3, max_length=3)]
    ) -> ToolResult:
        """Move the Franka TCP by a bounded base-frame xyz delta in meters."""
        self._check_cancelled()
        data = self.env.move_delta(coerce_vec3(delta_xyz, name="delta_xyz"))
        return ToolResult(data=data)

    @tool
    def rotate_delta(
        self, delta_rpy: Annotated[list[float], Field(min_length=3, max_length=3)]
    ) -> ToolResult:
        """Rotate the Franka TCP by a bounded base-frame rpy delta in radians."""
        self._check_cancelled()
        data = self.env.rotate_delta(coerce_vec3(delta_rpy, name="delta_rpy"))
        return ToolResult(data=data)

    @tool
    def set_gripper(
        self,
        open: bool | None = None,
        mode: Literal["open", "close"] | None = None,
    ) -> ToolResult:
        """Open or close the gripper and wait for feedback.

        Supply open=True/False or mode='open'/'close'. Both must agree if given.
        """
        target_open = resolve_gripper_open(open=open, mode=mode)
        self._check_cancelled()
        data = self.env.set_gripper(open=target_open)
        if data.get("aborted") or data.get("interrupted"):
            self._check_cancelled()
            if data.get("error") is None:
                reason = "aborted" if data.get("aborted") else "interrupted"
                data = {**data, "error": f"Franka gripper command was {reason}"}
        elif data.get("ok") is not True and data.get("error") is None:
            data = {**data, "error": "Franka did not confirm gripper arrival"}
        return ToolResult(data=data)

    set_gripper = set_gripper.wrap(args_schema=_GripperArgs)

    # These Python wrappers are deprecated in favor of set_gripper.
    # Remove both once the next release passes the full test suite.
    def open_gripper(self) -> ToolResult:
        """Open the gripper and wait for feedback."""
        return self.set_gripper(open=True)

    def close_gripper(self) -> ToolResult:
        """Close the gripper and wait for feedback."""
        return self.set_gripper(open=False)

    def make_vla_grasp_provider(self) -> ActionModelProvider:
        """Build the ActionModelProvider exposing the bounded ``vla_grasp`` tool."""
        if self.model is None:
            raise RuntimeError("vla_grasp requires --am-endpoint")
        driver = self._vla_driver

        def _prepare_input(
            drv: ActionModelDriver, params: Mapping[str, Any]
        ) -> dict[str, Any]:
            obs = dict(drv.get_policy_observation())
            obs["task_descriptions"] = params["prompt"] or self.task_description
            return obs

        def _format_result(result: ActionModelRunResult) -> dict[str, Any]:
            return {
                "ok": True,
                "chunks_executed": result.chunks_executed,
                "last_chunk": driver.last_chunk,
                "robot_state": self.env.get_robot_state(),
            }

        return _FrankaActionModelProvider(
            driver=driver,
            model=self.model,
            tool_name="vla_grasp",
            namespace="franka.vla",
            description="Run bounded real-world VLA action chunks for a local grasp attempt.",
            check_cancelled=self._check_cancelled,
            max_chunks_default=4,
            max_chunks_cap=20,
            extra_args=_VlaGraspArgs,
            prepare_input=_prepare_input,
            format_result=_format_result,
            preserve_result=False,
        )


def dump_state(
    primitives: FrankaPrimitives,
    state: EnvState,
    *,
    command: dict[str, Any] | None,
    result: dict[str, Any] | None,
    elapsed_s: float | None,
) -> StepRecord:
    """Capture robot state and synchronized camera artifacts in ``EnvState``."""
    observation = primitives.env.get_observation()
    robot_state = primitives.env.get_robot_state()
    metadata = primitives.env.get_camera_meta()
    with state.record_step(
        state=robot_state,
        command=command,
        result=result,
        elapsed_s=elapsed_s,
    ) as step:
        main_image = observation.get("main_images")
        if main_image is not None:
            state.save("wrist.png", main_image, step=step)
        extra_image = observation.get("extra_view_images")
        if extra_image is not None:
            extra_array = np.asarray(extra_image)
            if extra_array.ndim == 4:
                extra_array = extra_array[0]
            state.save("camera.png", extra_array, step=step)
        main_depth = observation.get("main_depths")
        if main_depth is not None:
            state.save("wrist_depth.npy", main_depth, step=step)
        extra_depth = observation.get("extra_view_depths")
        if extra_depth is not None:
            depth_array = np.asarray(extra_depth)
            if depth_array.ndim == 3:
                depth_array = depth_array[0]
            state.save("camera_depth.npy", depth_array, step=step)
        if metadata is not None:
            state.save("camera_meta.json", metadata, step=step)
    return state.get(step)


@tool(readonly=True, exclude=("state",))
def view_env_state(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read a Franka state snapshot and its synchronized RGB images."""
    images = []
    record = state.get(step)
    output = record.to_blob()
    for camera, key in (("camera", "image_cam_path"), ("wrist", "image_wrist_path")):
        name = f"{camera}.png"
        if state.exists(name, step=record.step_idx):
            output[key] = str(state.artifact_path(name, step=record.step_idx))
            images.append(
                recorded_image(
                    state.load_bytes(name, step=record.step_idx), record, camera, name
                )
            )
    return ToolResult.from_images(output, images)


@tool(readonly=True, exclude=("state",))
def view_camera_meta(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read camera intrinsics, crop, depth, and calibration metadata."""
    if not state.exists("camera_meta.json", step=step):
        return ToolResult(
            data={"error": "camera metadata is unavailable", "step": step}
        )
    return ToolResult(
        data={
            "step": state.get(step).step_idx,
            "camera_meta": state.load("camera_meta.json", step=step),
        }
    )
