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

"""Model-facing tools bound to one robot episode."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from components.tools.r1 import prompts
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.units import (
    CENTIMETERS,
    publish_tool_schema,
)
from rpent.dashboard.events import DashboardEventSink, NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.r1.scene import SceneCache
from rpent.r1.validation import READONLY_MEASUREMENT_TOOLS, measurement_tools
from rpent.session import EnvState
from rpent.tools import Tool, ToolResult
from rpent.tools.toolkit import Toolkit


def episode_tools(
    toolkit: R1Toolkit | None,
    owner: RecordedPerception,
    max_actions: int,
) -> list[Tool]:
    """Apply limits and measurement selectors to the bound robot tools."""
    batch, depth = owner.tool_profile(toolkit)
    segment = owner.segment
    if owner.rgb_only_segmentation or not owner.has_depth:
        segment = replace(
            segment,
            description=(
                "Segment one object in a recorded RGB view. Provide one object description "
                "or one [row, col] point with its observation step. Returns a mask_id and "
                "box [row_min, col_min, row_max, col_max] in image pixels."
            ),
        )
    projection = owner.back_project
    if depth and not owner.has_segmenter:
        schema = projection.input_schema
        props = schema["properties"]
        del props["mask_id"]
        props["camera"]["description"] = "Named camera, defaults to the overview."
        props["step"]["description"] = "Observation step of the pixel or box."
        props["z_range_m"]["description"] = (
            "For a box, keep points with result-frame z in [low, high]."
        )
        projection = replace(
            projection,
            description="Return a pixel's surface position or the median position of visible points in a box.",
            _input_schema=schema,
        )
    tools = [
        (owner.view_env, owner.cameras),
        (segment, owner.cameras if owner.has_segmenter else ()),
        (projection, depth),
        (batch, owner.cameras),
    ]
    return [
        publish_tool_schema(
            tool,
            cameras=cameras,
            max_actions=max_actions,
            centimeters=not owner.native_joint_actions,
        )
        for tool, cameras in tools
        if cameras or tool is batch
    ]


def openai_tool_schemas(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    """Serialize tool declarations to OpenAI function-calling schema dicts."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


class R1Toolkit(Toolkit):
    """Record a measured state and its camera views after each atomic action."""

    # Every atomic action records its own snapshot. The batch must not add one.
    _capture_observations = False

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        primitives: type[RecordedPerception],
        instructions: str,
        init_state_id: int | None = None,
        sam3_endpoint: str | None = None,
        output_dir: Path | str | None = None,
        record_artifacts: bool = False,
        dashboard_events: DashboardEventSink | None = None,
        memory: MemoryManager | None = None,
        image_size: int | None = None,
        max_actions_per_call: int | None = 4,
        native_image_size: bool = False,
        sim2real_seed: int | None = None,
        reasoning: bool = True,
        include_jaw_mm: bool = False,
    ) -> None:
        """Request a long edge in pixels. Some simulators treat 1024 as native.

        Set native_image_size to preserve the original camera resolution on all simulators.
        """
        self.init_state_id = init_state_id
        self._instructions = instructions
        self._episode_closed = False
        self.reasoning = reasoning
        self.max_actions_per_call = (
            4 if max_actions_per_call is None else max_actions_per_call
        )
        if self.max_actions_per_call < 1:
            raise ValueError("max_actions_per_call must be positive")
        resolved_image_size = (
            primitives.default_image_size if image_size is None else int(image_size)
        )
        if native_image_size:
            resolved_image_size = None
        if resolved_image_size is not None and resolved_image_size < 1:
            raise ValueError("image_size must be positive")
        self.image_size = resolved_image_size
        self.include_jaw_mm = bool(include_jaw_mm)
        self._last_sent_frame_version: int | None = None
        state = (
            EnvState(output_dir)
            if record_artifacts and output_dir is not None
            else None
        )
        super().__init__(
            dashboard_events=dashboard_events or NullDashboardEventSink(),
            state=state,
            memory=memory,
            action_model_available=False,
        )
        if sam3_endpoint:
            from components.models.sam3.client import Sam3Client
            from rpent.utils.rpc import make_rpc_client

            if runtime_kwargs.get("sam3_client") is not None:
                raise ValueError("Specify a SAM3 endpoint or a client, not both")
            runtime_kwargs = {
                **runtime_kwargs,
                "sam3_client": Sam3Client(make_rpc_client(sam3_endpoint)),
            }
        # Invalid calibration and first readings are simulator failures.
        try:
            self._primitives: RecordedPerception = primitives(
                state=state,
                check_cancelled=self.raise_if_cancelled,
                record_artifacts=state is not None,
                sim2real_seed=sim2real_seed,
                **runtime_kwargs,
            )
            self._primitives.display_size = resolved_image_size
            self._task = self._primitives.env.get_task_language()
            self._record_observation()
        except (ValueError, KeyError) as exc:
            raise RuntimeError(
                f"Simulator calibration or first observation failed: {exc}"
            ) from exc
        self.add_tools(self._episode_tools())

    def _record_observation(self, **kwargs: Any) -> None:
        record = self._primitives.record_observation(**kwargs)
        if record is not None:
            self._publish_step(record)
        self._recorded_env_steps = self._primitives.env_steps

    def _episode_tools(self) -> list[Tool]:
        return episode_tools(self, self._primitives, self.max_actions_per_call)

    def render_prompts(self, **options: object) -> tuple[str, str]:
        """Render the episode instructions using the same limits as execution."""
        variables = {
            **options,
            **self._primitives.episode_options(),
            "max_actions_per_call": self.max_actions_per_call,
            "include_jaw_mm": self.include_jaw_mm,
            "reasoning": self.reasoning,
            "measurements": measurement_tools(self._tools),
        }
        return self._primitives.system_prompt(
            self._instructions, variables
        ), prompts.USER_PROMPT

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return the declarations actually available in this episode."""
        return openai_tool_schemas(self.list_tools())

    @property
    def argument_hints(self) -> dict[str, str]:
        """Keep retry instructions separate from the model's tool schemas."""
        return {"execute_actions": self._primitives.action_hint}

    def _register_common_tools(self) -> None:
        """Register no filesystem tools; rollouts use only robot tools."""

    @property
    def finalize_on_exit(self) -> bool:
        """Return whether the evaluator must collect a terminal verdict."""
        return self._primitives.finish_now is not None

    def _model_feedback(self, result: ToolResult) -> ToolResult:
        native_joints = self._primitives.native_joint_actions
        if not native_joints:
            result.data = CENTIMETERS.payload(result.data)
            result.data.pop("position_unit", None)
        # Convert the last measured pose, but never query a failed simulator.
        if result.execution_uncertain or self.infrastructure_error is not None:
            return result
        current_version = self._primitives.frame_version
        if self._last_sent_frame_version != current_version:
            if native_joints:
                result.data["coordinates"] = self._primitives.coordinate_description()
            else:
                result.data["coordinates"] = CENTIMETERS.payload(
                    self._primitives.coordinate_description()
                )
                result.data["position_unit"] = "cm"
            self._last_sent_frame_version = current_version
        return result

    def _robot_state(self, measured: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build public feedback without modifying the recorded measurement."""
        robot = self._primitives
        if robot.infrastructure_error is not None:
            # A failed command may have moved the robot. Never query it again.
            state = robot.latest_snapshot.state.copy()
        else:
            if measured is None:
                measured = robot.robot_state()
            state = {**measured, **robot.terminal_flags(measured)}
        for key in robot.private_state_fields:
            state.pop(key, None)
        if self.include_jaw_mm and robot.infrastructure_error is None:
            jaw = robot.jaw_mm()
            if isinstance(jaw, Mapping):
                for arm, value in jaw.items():
                    if isinstance(state.get(arm), Mapping):
                        state[arm] = {**state[arm], "jaw_mm": round(float(value), 1)}
            elif jaw is not None:
                state["jaw_mm"] = round(float(jaw), 1)
                state.pop("finger_gap_m", None)
        else:
            state.pop("jaw_mm", None)
            for arm in ("left", "right"):
                if isinstance(state.get(arm), Mapping) and "jaw_mm" in state[arm]:
                    arm_state = dict(state[arm])
                    arm_state.pop("jaw_mm", None)
                    state[arm] = arm_state
        return state

    def _opening_views(self) -> tuple[list[bytes], list[dict[str, Any]]]:
        return self._primitives.collect_views("all")

    def initial_observation(self) -> ToolResult:
        """Return the task, measured initial state, and step=0 camera views."""
        step = self._primitives.latest_step
        images, summaries = self._opening_views()
        obs = ToolResult(
            data={
                "task": self._task,
                "state": {
                    "step": step,
                    **self._robot_state(self._primitives.latest_snapshot.state),
                },
                "images": summaries,
            },
            images=images,
        )
        return self._model_feedback(obs)

    def _execute_validated_tool(
        self, tool: Tool, input_dict: dict[str, Any], parameters: BaseModel
    ) -> ToolResult:
        """Preserve execution uncertainty and attach the latest frame to feedback."""
        if self.infrastructure_error is not None:
            # The local planner can still report failure without touching the robot.
            if tool.name == "finish" and input_dict.get("status") == "failure":
                return super()._execute_validated_tool(tool, input_dict, parameters)
            return ToolResult(
                data={"error": "episode is no longer usable"}, execution_uncertain=True
            )
        result = super()._execute_validated_tool(tool, input_dict, parameters)
        if result.execution_uncertain and self.infrastructure_error is None:
            self._primitives.infrastructure_error = {
                "action": tool.name,
                "message": "native outcome uncertain",
            }
        with self._primitives._perception_lock:
            return self._model_feedback(result)

    def execute_readonly_batch(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> list[ToolResult]:
        """Run measurements on one snapshot, preserving request order."""
        if any(name not in READONLY_MEASUREMENT_TOOLS for name, _ in calls):
            raise ValueError("Only segment and back_project may share a turn")
        try:
            checked = []
            for name, args in calls:
                tool = self._tools[name]
                checked.append(
                    (
                        tool,
                        args,
                        tool.args_schema.model_validate(args, strict=True),
                    )
                )
        except (ValueError, KeyError):
            return [
                ToolResult(
                    data={"error": "Invalid measurement batch. No tool executed."}
                )
                for _ in calls
            ]
        with self._primitives.group_text_queries(calls):
            return [self._execute_validated_tool(*call) for call in checked]

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
        start_frame_version: int | None = None,
    ) -> ToolResult:
        if self.infrastructure_error is not None:
            return ToolResult(
                data={
                    **result,
                    "status": "error",
                    "error": "native action outcome is uncertain",
                    "state_stale": True,
                    "start_frame_version": start_frame_version,
                    "step": self._primitives.latest_step,
                }
            )
        robot = self._primitives
        advanced = robot.env_steps > self._recorded_env_steps
        if "error" in result:
            data: dict[str, Any] = {"status": "error", "error": result["error"]}
        else:
            data = {"status": result["status"]}
            if "reason" in result:
                data["reason"] = result["reason"]
        if robot.merge_action_result_fields:
            data.update(result)
        else:
            for key in (
                "position_error_m",
                "rotation_error_rad",
                "opening_error",
                "env_steps",
            ):
                if key in result:
                    data[key] = result[key]
        data["step"] = robot.latest_step + int(advanced)
        measured = None
        if advanced or data["status"] != "error":
            measured = robot.robot_state()
            data.update(self._robot_state(measured))
        data.update(
            start_frame_version=start_frame_version, frame_version=robot.frame_version
        )
        if advanced:
            self._record_observation(
                state=measured, command=command, result=data, elapsed_s=elapsed_s
            )
        return ToolResult(data=data)

    def settled_state(self, batch_start: int) -> dict[str, Any]:
        """Refresh the batch's unpublished snapshot after native settling."""
        robot = self._primitives
        measured = robot.robot_state()
        if robot.latest_step > batch_start:
            snapshot = robot.latest_snapshot
            snapshot.state = measured
            snapshot.frame_version = robot.frame_version
            snapshot.cameras.clear()
            flags = robot.terminal_flags(measured)
            snapshot.terminated = flags["terminated"]
            snapshot.truncated = flags["truncated"]
            self._recorded_env_steps = robot.env_steps
        elif robot.env_steps > self._recorded_env_steps:
            # Settling alone advanced physics. The previous view was already sent.
            self._record_observation(state=measured)
        return measured

    def finalize_episode(self) -> ToolResult:
        """Collect the terminal verdict for an explicit-finalization environment."""
        finish = self._primitives.finish_now
        if finish is None:
            raise ValueError("This environment does not expose evaluator finalization")
        return finish()

    def solved(self) -> bool:
        return self._primitives.native_success()

    def progress(self) -> float | None:
        val = self._primitives.progress()
        return None if val is None else float(val)

    @property
    def truncated(self) -> bool:
        # The evaluator can pass the final state without taking another step.
        return bool(self._primitives.latest_snapshot.truncated) and not (
            self.finalize_on_exit and self.solved()
        )

    @property
    def infrastructure_error(self) -> dict[str, Any] | None:
        return self._primitives.infrastructure_error

    @property
    def sam3_service_errors(self) -> list[dict[str, Any]]:
        return self._primitives.sam3_service_errors

    def completion_result(self) -> dict[str, Any] | None:
        if self.infrastructure_error is not None:
            return {"status": "error", "reason": "infrastructure_error"}
        if self._primitives.ended:
            return {
                **(self._primitives.terminal_result or {}),
                "status": "completed",
                "success": self.solved(),
                "truncated": self.truncated,
            }
        return None

    def close(self) -> None:
        if self._episode_closed:
            return
        self._episode_closed = True
        super().close()
        if self._state is not None and self._primitives.frames:
            self._state.save("episode.mp4", self._primitives.frames, step=None, fps=20)


@contextmanager
def bind_episode(
    primitives: type[RecordedPerception],
    env: Any,
    instructions: Path,
    *,
    init_state_id: int | None,
    max_episode_steps: int,
    sam3_client: Any = None,
    cache: SceneCache | None = None,
    primitive_options: dict[str, Any] | None = None,
    toolkit_type: type[R1Toolkit] = R1Toolkit,
    **options: Any,
) -> Iterator[R1Toolkit]:
    """Create fresh tool history for a reset scene. Drop the scene on an uncertain action."""
    kit = toolkit_type(
        primitives=primitives,
        init_state_id=init_state_id,
        instructions=instructions.read_text(),
        runtime_kwargs={
            "env": env,
            "sam3_client": sam3_client,
            "max_episode_steps": max_episode_steps,
            **(primitive_options or {}),
        },
        **options,
    )
    try:
        yield kit
    finally:
        kit.close()
        if cache is not None and kit.infrastructure_error:
            cache.discard()
