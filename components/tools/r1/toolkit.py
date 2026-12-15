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

import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from components.tools.r1 import prompts
from components.tools.r1.actions import ActionBatch
from components.tools.r1.geometry import NATIVE_SIZE
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.units import (
    CENTIMETERS,
    EPISODE_CONTRACT_VERSION,
    checked_tool,
    publish_tool_schema,
    strict_tool,
)
from rpent.dashboard.events import DashboardEventSink, NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.r1.scene import SceneCache
from rpent.r1.validation import READONLY_MEASUREMENT_TOOLS
from rpent.session import EnvState
from rpent.tools import Tool, ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger(__name__)


def episode_tools(
    toolkit: R1Toolkit,
    owner: RecordedPerception,
    max_actions: int,
) -> list[Tool]:
    """Apply limits and measurement selectors to the bound robot tools."""
    profile = getattr(owner, "tool_profile", None)
    if profile is not None:
        batch, camera_groups = profile(toolkit, owner)
    else:
        batch = getattr(owner, "action_batch", ActionBatch)(toolkit).execute_actions
        camera_groups = (owner.cameras,) * 3
    schema = batch.input_schema
    schema["properties"]["actions"]["maxItems"] = max_actions
    batch = replace(
        batch,
        _input_schema=schema,
        description=batch.description.replace("1..K", f"1..{max_actions}"),
    )
    segment = owner.segment
    if owner.rgb_only_segmentation:
        segment = replace(
            segment,
            description=(
                "Segment one object in a recorded RGB view. Provide one object description "
                "or one [row, col] point with its observation step. Returns a mask_id and "
                "box [row_min, col_min, row_max, col_max] in image pixels."
            ),
        )
    perception_tools = zip(
        (owner.view_env, segment, owner.back_project), camera_groups, strict=True
    )
    declarations = [
        (decl, cameras)
        for decl, cameras in perception_tools
        if cameras and (decl.name != "segment" or owner.has_segmenter)
    ]
    tools = []
    for declaration, cameras in (*declarations, (batch, camera_groups[0])):
        if owner.native_joint_actions:
            declaration = checked_tool(
                strict_tool(declaration, cameras=cameras), centimeters=False
            )
        else:
            declaration = publish_tool_schema(declaration, cameras=cameras)
        tools.append(declaration)
    return tools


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
        reasoning: bool = True,
        include_jaw_mm: bool = False,
        sim2real: Any = None,
        sim2real_seed: int | None = None,
    ) -> None:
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
        self.record_artifacts = record_artifacts and output_dir is not None
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.workflow_stats: dict[str, Any] = {"perception_seconds": 0.0}
        self._started = time.perf_counter()
        self._native_success_seconds: float | None = None
        state = EnvState(self.output_dir) if self.record_artifacts else None
        super().__init__(
            dashboard_events=dashboard_events or NullDashboardEventSink(),
            state=state,
            memory=memory,
            action_model_available=False,
        )
        self._images_sent = 0
        self._images_lock = threading.Lock()
        self.action_error: dict[str, Any] | None = None
        if sam3_endpoint:
            from components.models.sam3.client import Sam3Client
            from rpent.utils.rpc import make_rpc_client

            if runtime_kwargs.get("sam3_client") is not None:
                raise ValueError("Specify a SAM3 endpoint or a client, not both")
            runtime_kwargs = {
                **runtime_kwargs,
                "sam3_client": Sam3Client(make_rpc_client(sam3_endpoint)),
            }
        self._primitives: RecordedPerception = primitives(
            state=state,
            check_cancelled=self.raise_if_cancelled,
            record_artifacts=self.record_artifacts,
            **runtime_kwargs,
        )
        if sim2real is not None or sim2real_seed is not None:
            self._primitives.configure_sim2real(sim2real, episode_seed=sim2real_seed)
        if resolved_image_size is not None and resolved_image_size != NATIVE_SIZE:
            self._primitives.display_size = resolved_image_size
        self._task = self._primitives.env.get_task_language()
        record = self._primitives.record_observation()
        if record is not None:
            self._publish_step(record)
        self._recorded_env_steps = 0
        self.add_tools(self._episode_tools())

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
        }
        system = (
            self._primitives.joint_system_prompt(variables)
            if self._primitives.native_joint_actions
            else prompts.system_prompt(self._instructions, variables)
        )
        if "segment" not in self._tools and "back_project" in self._tools:
            system += "\n\nSegmentation is disabled for this episode. Use pixels or boxes for back_project."
        return system, prompts.user_prompt(variables)

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return the declarations actually available in this episode."""
        return openai_tool_schemas(self.list_tools())

    def _register_common_tools(self) -> None:
        """Register no filesystem tools; rollouts use only robot tools."""

    def frame_version(self, *, refresh: bool = False) -> int:
        if self._primitives.native_joint_actions:
            return 0
        if refresh:
            self._primitives.refresh_coordinates()
        return self._primitives.coordinates.version

    @property
    def finalize_on_exit(self) -> bool:
        """Return whether the evaluator must collect a terminal verdict."""
        return self._primitives.finalize_on_exit

    def _model_feedback(self, result: ToolResult) -> ToolResult:
        native_joints = self._primitives.native_joint_actions
        if not native_joints:
            result.data = CENTIMETERS.payload(result.data)
            result.data.pop("position_unit", None)
        current_version = self.frame_version()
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

    def _robot_state(self) -> dict[str, Any]:
        raw_state = self._primitives.model_robot_state()
        state = {**raw_state, **self._primitives.terminal_flags(raw_state)}
        if self.include_jaw_mm:
            jaw_fn = getattr(self._primitives, "jaw_mm", None)
            if callable(jaw_fn):
                jaw = jaw_fn()
                if isinstance(jaw, Mapping):
                    for arm, value in jaw.items():
                        if isinstance(state.get(arm), Mapping):
                            state[arm] = {
                                **state[arm],
                                "jaw_mm": round(float(value), 1),
                            }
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

    def _collect_views(
        self, camera: str, step: int
    ) -> tuple[list[bytes], list[dict[str, Any]]]:
        names = self._primitives.cameras if camera == "all" else (camera,)
        images: list[bytes] = []
        summaries: list[dict[str, Any]] = []
        for name in names:
            _, _, cap, _, displayed, metadata = self._primitives._query_view(name, step)
            images.append(cap.annotated_png(displayed))
            summaries.append({"camera": name, "size": metadata["size"]})
        return images, summaries

    def _opening_views(self, step: int) -> list[tuple[bytes, dict[str, Any]]]:
        images, summaries = self._collect_views("all", step)
        return list(zip(images, summaries, strict=True))

    def initial_observation(self) -> ToolResult:
        """Return the task, measured initial state, and step=0 camera views."""
        self._started = time.perf_counter()
        step = self._primitives.latest_step
        opening_items = self._opening_views(step)
        obs = ToolResult(
            data={
                "task": self._task,
                "state": {"step": step, **self._robot_state()},
                "images": [summary for _, summary in opening_items],
            },
            images=[frame for frame, _ in opening_items],
        )
        obs = self._model_feedback(obs)
        self._count_images(obs)
        return obs

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Run through RPent's validation, cancellation and exclusive action guard."""
        if self.infrastructure_error is not None:
            return ToolResult(
                data={"error": "episode is no longer usable"}, execution_uncertain=True
            )
        started = time.perf_counter()
        result = super().execute_tool(name, input_dict)
        if result.execution_uncertain and self.infrastructure_error is None:
            self.action_error = {"action": name, "message": "native outcome uncertain"}
        if self.solved() and self._native_success_seconds is None:
            self._native_success_seconds = time.perf_counter() - self._started
        elapsed = time.perf_counter() - started
        with self._primitives._perception_lock:
            timings = self.workflow_stats.setdefault("tool_seconds_by_name", {})
            timings[name] = timings.get(name, 0.0) + elapsed
            if name in READONLY_MEASUREMENT_TOOLS:
                self.workflow_stats["perception_seconds"] += elapsed
            if not result.is_error:
                result = self._model_feedback(result)
        self._count_images(result)
        return result

    def execute_readonly_batch(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> list[ToolResult]:
        """Run measurements on one snapshot, preserving request order."""
        if any(name not in READONLY_MEASUREMENT_TOOLS for name, _ in calls):
            raise ValueError("Only segment and back_project may share a turn")
        try:
            for name, args in calls:
                self._tools[name].args_schema.model_validate(args, strict=True)
        except (ValueError, KeyError):
            return [
                ToolResult(
                    data={"error": "Invalid measurement batch. No tool executed."}
                )
                for _ in calls
            ]
        with self._primitives.group_text_queries(calls):
            return [self.execute_tool(name, arguments) for name, arguments in calls]

    def _count_images(self, result: ToolResult) -> None:
        with self._images_lock:
            self._images_sent += len(result.images)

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
        advanced = self._primitives.env_steps > self._recorded_env_steps
        step = (
            self._primitives.latest_step + 1
            if advanced
            else self._primitives.latest_step
        )
        if "error" in result:
            data: dict[str, Any] = {"status": "error", "error": result["error"]}
        else:
            data = {"status": result["status"]}
            if "reason" in result:
                data["reason"] = result["reason"]
        if self._primitives.merge_action_result_fields:
            data.update(result)
        for key in (
            "position_error_m",
            "rotation_error_rad",
            "opening_error",
            "env_steps",
        ):
            if key in result:
                data[key] = result[key]
        data["step"] = step
        if advanced or data["status"] != "error":
            data.update(self._robot_state())
        data["start_frame_version"] = start_frame_version
        data["frame_version"] = self.frame_version()
        if advanced:
            capture_started = time.perf_counter()
            record = self._primitives.record_observation(
                command=command, result=data, elapsed_s=elapsed_s
            )
            if record is not None:
                self._publish_step(record)
            self.workflow_stats["observation_capture_seconds"] = (
                self.workflow_stats.get("observation_capture_seconds", 0.0)
                + time.perf_counter()
                - capture_started
            )
            self._recorded_env_steps = self._primitives.env_steps
        return ToolResult(data=data)

    def finalize_episode(self) -> ToolResult:
        """Collect the terminal verdict for an explicit-finalization environment."""
        if not self.finalize_on_exit:
            raise ValueError("This environment does not expose evaluator finalization")
        return self._primitives.finish_now()

    def solved(self) -> bool:
        return self._primitives.native_success()

    def progress(self) -> float | None:
        val = self._primitives.progress()
        return None if val is None else float(val)

    @property
    def truncated(self) -> bool:
        return bool(self._primitives.latest_snapshot.truncated)

    @property
    def infrastructure_error(self) -> dict[str, Any] | None:
        return self._primitives.infrastructure_error or self.action_error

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
        if self.record_artifacts and self._state is not None:
            if self._primitives.frames:
                self._state.save(
                    "episode.mp4", self._primitives.frames, step=None, fps=20
                )
            contract: dict[str, Any] = {
                "position_unit": "cm",
                "coordinate_contract": "episode_coordinates_v2",
            }
            if self._primitives.native_joint_actions:
                contract = {"coordinate_contract": "joint_position_target"}
            contract.update(self._primitives.episode_options())
            self._state.save(
                "rollout.json",
                {
                    **contract,
                    "episode_contract_version": EPISODE_CONTRACT_VERSION,
                    "reasoning": self.reasoning,
                    "image_size": self.image_size,
                    "max_actions_per_call": self.max_actions_per_call,
                    "native_success_seconds": self._native_success_seconds,
                    **self.workflow_stats,
                    "images_sent": self._images_sent,
                    "env_steps": self._primitives.env_steps,
                    "observations": self._primitives.latest_step + 1,
                },
                step=None,
            )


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
    if options.get("sim2real") is not None:
        options.setdefault("sim2real_seed", init_state_id)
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
            cache.close()
