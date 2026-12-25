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

"""Model-facing rollout toolkit composing a robot adapter, RGB-D store, and perception."""

from __future__ import annotations

import json
import os
import traceback
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from components.tools.rollout import prompts
from components.tools.rollout.actions import ActionExecutionHooks
from components.tools.rollout.adapter import RobotAdapter
from components.tools.rollout.perception import PerceptionTools
from components.tools.rollout.schema import Centimeters, publish_tool_schema
from components.tools.rollout.store import ObservationStore
from rpent.components.env.scene import SceneCache
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Tool, ToolResult, ToolValidationError
from rpent.tools.toolkit import ToolCancelled, Toolkit
from rpent.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["RolloutToolkit", "bind_episode", "resolve_render_quality"]


def resolve_render_quality(value: str | None) -> str:
    """Resolve the simulator renderer quality before selecting a cached scene."""
    quality = (value or os.getenv("RPENT_RENDER_QUALITY") or "fast").strip().lower()
    if quality not in ("fast", "high"):
        raise ValueError("render_quality must be fast or high")
    return quality


def _build_tools(
    adapter: RobotAdapter,
    perception: PerceptionTools,
    batch_tool: Tool,
    *,
    max_actions: int,
    units: Centimeters,
) -> list[Tool]:
    """Apply episode limits, camera enums, and centimetre schemas to bound tools."""
    depth = adapter.depth_cameras()
    projection = perception.back_project
    if depth and not perception.has_segmenter:
        schema = projection.input_schema
        props = schema["properties"]
        del props["mask_id"]
        props["camera"]["description"] = "Named camera, defaults to the overview."
        props["step"]["description"] = "Observation step of the pixel or box."
        props["z_range_m"]["description"] = (
            "For a box, keep points with result-frame z in [low, high]."
        )
        projection = projection.wrap(
            description="Return a pixel's surface position or the median position of visible points in a box.",
            input_schema=schema,
            args_schema=projection.args_schema,
        )
    tools = [
        (perception.view_env, adapter.cameras),
        (perception.segment, adapter.cameras if perception.has_segmenter else ()),
        (projection, depth),
        (batch_tool, adapter.cameras),
    ]
    return [
        publish_tool_schema(
            declaration,
            cameras=cameras,
            max_actions=max_actions,
            units=units,
        )
        for declaration, cameras in tools
        if cameras or declaration is batch_tool
    ]


class RolloutToolkit(Toolkit):
    """Standard :class:`~rpent.tools.toolkit.Toolkit` orchestrating one rollout episode.

    Composes a simulator :class:`~components.tools.rollout.adapter.RobotAdapter`,
    an in-memory :class:`~components.tools.rollout.store.ObservationStore`,
    :class:`~components.tools.rollout.perception.PerceptionTools`, and the
    adapter's :class:`~components.tools.rollout.actions.ActionBatch`.
    """

    _capture_observations = False

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        adapter: type[RobotAdapter],
        instructions: str,
        init_state_id: int | None = None,
        sam3_client: Any = None,
        sam3_endpoint: str | None = None,
        segment_min_score: float = 0.2,
        output_dir: Path | str | None = None,
        record_artifacts: bool = False,
        image_size: int | None = None,
        max_actions_per_call: int | None = 4,
        native_image_size: bool = False,
        reasoning: bool = True,
        include_jaw_mm: bool = False,
    ) -> None:
        """Request a long edge in pixels, or set ``native_image_size=True`` for original resolution."""
        state = (
            EnvState(output_dir)
            if record_artifacts and output_dir is not None
            else None
        )
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=state,
            memory=None,
            include_common_tools=False,
        )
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
            adapter.default_image_size if image_size is None else int(image_size)
        )
        if native_image_size:
            resolved_image_size = None
        if resolved_image_size is not None and resolved_image_size < 1:
            raise ValueError("image_size must be positive")
        self.image_size = resolved_image_size
        self.include_jaw_mm = bool(include_jaw_mm)
        self._last_sent_frame_version: int | None = None
        self._owned_sam3_rpc: Any = None

        resolved_sam3 = sam3_client
        adapter_kwargs = dict(runtime_kwargs)
        if "sam3_client" in adapter_kwargs:
            extra_sam3 = adapter_kwargs.pop("sam3_client")
            if resolved_sam3 is not None and extra_sam3 is not None:
                raise ValueError("Specify sam3_client once")
            resolved_sam3 = extra_sam3 if resolved_sam3 is None else resolved_sam3
        if sam3_endpoint:
            from components.models.sam3.client import Sam3Client
            from rpent.utils.rpc import make_rpc_client

            if resolved_sam3 is not None:
                raise ValueError("Specify a SAM3 endpoint or a client, not both")
            self._owned_sam3_rpc = make_rpc_client(sam3_endpoint)
            resolved_sam3 = Sam3Client(self._owned_sam3_rpc)

        def _persist_failure(detail: dict[str, Any]) -> None:
            if self._state is not None:
                self._state.save("infrastructure_error.json", detail, step=None)

        # Invalid calibration and first readings are simulator failures.
        try:
            self._adapter: RobotAdapter = adapter(
                check_cancelled=self.raise_if_cancelled,
                on_failure=_persist_failure if self._state is not None else None,
                **adapter_kwargs,
            )
            self._units = Centimeters(self._adapter.extra_length_fields)
            self._store = ObservationStore(
                cameras=self._adapter.cameras,
                capture=lambda cam: self._adapter.capture(cam),
                capture_all=lambda: self._adapter.capture_all(),
                annotate=lambda img, cal, st: self._adapter.annotate(img, cal, st),
                state=self._state,
                record_artifacts=self._state is not None,
                capture_every_step=self._adapter.capture_every_step,
                display_size=resolved_image_size,
                keep_raw_png=resolved_sam3 is not None,
                refresh_after_capture=self._refresh_after_capture,
                on_capture_error=self._on_capture_error,
            )
            self._perception = PerceptionTools(
                self._adapter,
                self._store,
                sam3_client=resolved_sam3,
                segment_min_score=segment_min_score,
            )
            hooks = ActionExecutionHooks(
                check_cancelled=self.raise_if_cancelled,
                record_action_state=self.get_env_state,
                public_state=self._robot_state,
                is_ended=lambda: self.ended,
            )
            batch_owner = self._adapter.action_batch_type()(
                self._adapter, self._store, hooks
            )
            self._task = self._adapter.env.get_task_language()
            self._record_observation()
            self.add_tools(
                _build_tools(
                    self._adapter,
                    self._perception,
                    batch_owner.execute_actions,
                    max_actions=self.max_actions_per_call,
                    units=self._units,
                )
            )
        except (ValueError, KeyError) as exc:
            self._close_owned_sam3_rpc()
            raise RuntimeError(
                f"Simulator calibration or first observation failed: {exc}"
            ) from exc
        except BaseException:
            self._close_owned_sam3_rpc()
            raise

    @property
    def adapter(self) -> RobotAdapter:
        """Bound simulator adapter."""
        return self._adapter

    @property
    def store(self) -> ObservationStore:
        """Episode in-memory RGB-D observation and mask store."""
        return self._store

    @property
    def perception(self) -> PerceptionTools:
        """Perception tools (``view_env``, ``segment``, ``back_project``)."""
        return self._perception

    @property
    def ended(self) -> bool:
        """Whether the adapter or latest snapshot reports episode termination/truncation."""
        if self._adapter.ended:
            return True
        if self._store.steps:
            snap = self._store.latest_snapshot
            return snap.terminated or snap.truncated
        return False

    def _on_capture_error(self, error: Exception) -> None:
        if self._adapter.infrastructure_error is None:
            self._adapter.record_failure(
                {
                    "stop_reason": "runtime_failure",
                    "error": f"{type(error).__name__}: {error}",
                    "execution_uncertain": False,
                }
            )

    def _refresh_after_capture(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, bool] | None:
        if not self._store.steps or self._adapter.infrastructure_error is not None:
            return None
        snap = self._store.latest_snapshot
        flags = self._adapter.terminal_flags(state)
        if (flags["terminated"] and not snap.terminated) or (
            flags["truncated"] and not snap.truncated
        ):
            fresh = self._adapter.robot_state()
            flags = self._adapter.terminal_flags(fresh)
            return fresh, flags["terminated"], flags["truncated"]
        return None

    def _record_observation(
        self,
        *,
        state: dict[str, Any] | None = None,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float | None = None,
    ) -> None:
        if state is None:
            state = self._adapter.robot_state()
        flags = self._adapter.terminal_flags(state)
        self._store.record(
            state,
            frame_version=self._adapter.frame_version,
            terminated=flags["terminated"],
            truncated=flags["truncated"],
            env_steps=self._adapter.env_steps,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        )
        self._recorded_env_steps = self._adapter.env_steps

    def render_prompts(self, **options: object) -> tuple[str, str]:
        """Render the episode instructions using the same limits as execution."""
        variables = {
            **options,
            **self._adapter.episode_options(),
            "max_actions_per_call": self.max_actions_per_call,
            "include_jaw_mm": self.include_jaw_mm,
            "reasoning": self.reasoning,
            "measurements": self.readonly_tools,
        }
        return self._adapter.system_prompt(
            self._instructions, variables
        ), prompts.USER_PROMPT

    @property
    def readonly_tools(self) -> tuple[str, ...]:
        """Read-only measurement tools eligible for batched execution."""
        return tuple(
            name for name in prompts.READONLY_MEASUREMENT_TOOLS if name in self._tools
        )

    @property
    def argument_hints(self) -> dict[str, str]:
        """Keep retry instructions separate from the model's tool schemas."""
        hints = {
            "execute_actions": self._adapter.action_hint,
            "segment": (
                "Supply exactly one non-empty prompt or point [row,col]; "
                "follow the tool's camera/step requirements."
            ),
            "back_project": (
                "Supply exactly one pixel, box or mask_id; "
                "pixel/box must match the displayed camera and frame."
                if self._perception.has_segmenter
                else "Supply exactly one pixel or box from a displayed view."
            ),
        }
        return {name: hint for name, hint in hints.items() if name in self._tools}

    def _model_feedback(self, result: ToolResult) -> ToolResult:
        result.data = self._units.payload(result.data)
        result.data.pop("position_unit", None)
        # Convert the last measured pose, but never query a failed simulator.
        if result.execution_uncertain or self.infrastructure_error is not None:
            return result
        current_version = self._adapter.frame_version
        if self._last_sent_frame_version != current_version:
            result.data["coordinates"] = self._units.payload(
                self._adapter.coordinate_description()
            )
            result.data["position_unit"] = "cm"
            self._last_sent_frame_version = current_version
        return result

    def _robot_state(self, measured: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build public feedback without modifying the recorded measurement."""
        robot = self._adapter
        if robot.infrastructure_error is not None:
            state = self._store.latest_snapshot.state.copy()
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
        return self._store.collect_views("all")

    def initial_observation(self) -> ToolResult:
        """Return the task, measured initial state, and step=0 camera views."""
        step = self._store.latest_step
        try:
            images, summaries = self._opening_views()
            obs = ToolResult(
                data={
                    "task": self._task,
                    "state": {
                        "step": step,
                        **self._robot_state(self._store.latest_snapshot.state),
                    },
                    "images": summaries,
                },
                images=images,
            )
            with self._store.lock:
                obs = self._model_feedback(obs)
            json.dumps(obs.data, allow_nan=False)
        except ToolCancelled:
            raise
        except Exception as exc:
            logger.exception("Initial observation failed")
            self._on_capture_error(exc)
            return ToolResult(
                data={"error": str(exc)},
                execution_uncertain=bool(
                    (self.infrastructure_error or {}).get("execution_uncertain", False)
                ),
            )
        return obs

    def _skip_feedback_scaling(self, tool: Tool, result: ToolResult) -> bool:
        code = result.data.get("code")
        if code in {"tool_limit", "tool_result_serialization_failed"}:
            return True
        err = result.data.get("error")
        return isinstance(err, str) and err.startswith(f"bad arguments for {tool.name}")

    def _finalize_tool_result(self, tool: Tool, result: ToolResult) -> ToolResult:
        """Apply centimetre feedback scaling, strict JSON check, and fault latching."""
        uncertain_on_error = tool.may_have_side_effects_on_error
        if result.data.get("code") == "tool_result_serialization_failed":
            result.execution_uncertain = (
                result.execution_uncertain or uncertain_on_error
            )
        elif not self._skip_feedback_scaling(tool, result):
            try:
                with self._store.lock:
                    result = self._model_feedback(result)
                json.dumps(result.data, allow_nan=False)
            except (TypeError, ValueError) as exc:
                logger.exception("Tool %s returned invalid feedback", tool.name)
                result = ToolResult(
                    data={"error": f"tool {tool.name} returned non-JSON data: {exc}"},
                    execution_uncertain=result.execution_uncertain
                    or uncertain_on_error,
                )
        if result.execution_uncertain:
            if self.infrastructure_error is None:
                self._adapter.record_failure(
                    {
                        "action": tool.name,
                        "message": "native outcome uncertain",
                        "execution_uncertain": True,
                    }
                )
            elif not self.infrastructure_error.get("execution_uncertain"):
                self._adapter.record_failure(
                    {**self.infrastructure_error, "execution_uncertain": True}
                )
        return result

    def _unusable_episode_result(self) -> ToolResult:
        assert self.infrastructure_error is not None
        return ToolResult(
            data={"error": "episode is no longer usable"},
            execution_uncertain=bool(
                self.infrastructure_error.get("execution_uncertain", True)
            ),
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Validate and execute one registered tool call via :meth:`Toolkit.execute_tool`."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        if self.infrastructure_error is not None:
            try:
                tool.validated_kwargs(input_dict)
            except ToolValidationError as exc:
                return exc.to_result()
            return self._unusable_episode_result()
        result = super().execute_tool(name, input_dict)
        return self._finalize_tool_result(tool, result)

    def _invoke_admitted(
        self, tool: Tool, input_dict: dict[str, Any], kwargs: dict[str, Any]
    ) -> ToolResult:
        """Run one read-only tool already admitted by :meth:`readonly_batch_operation`."""
        if self.infrastructure_error is not None:
            return self._unusable_episode_result()
        uncertain_on_error = tool.may_have_side_effects_on_error
        handler_started = False
        try:
            self.raise_if_cancelled()
            handler_started = True
            result = tool(**kwargs)
        except TypeError as exc:
            result = ToolResult(
                data={
                    "error": f"bad arguments for {tool.name}: {exc}",
                    "got": dict(input_dict),
                },
                execution_uncertain=handler_started and uncertain_on_error,
            )
        except ToolCancelled as exc:
            result = ToolResult(
                data={
                    "error": str(exc),
                    "code": "tool_cancelled",
                    "interrupted": True,
                },
                execution_uncertain=handler_started and uncertain_on_error,
            )
        except Exception as exc:
            logger.exception("Tool %s failed", tool.name)
            result = ToolResult(
                data={"error": str(exc), "traceback": traceback.format_exc()},
                execution_uncertain=handler_started and uncertain_on_error,
            )
        return self._finalize_tool_result(tool, result)

    def execute_readonly_batch(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> list[ToolResult]:
        """Run registered read-only measurements on one snapshot, preserving request order."""
        allowed = self.readonly_tools
        if any(name not in allowed for name, _ in calls):
            raise ValueError(
                f"Only registered read-only tools ({', '.join(allowed) or 'none'}) may share a turn"
            )
        checked: list[tuple[Tool, dict[str, Any], dict[str, Any]]] = []
        try:
            for name, args in calls:
                tool = self._tools[name]
                checked.append((tool, args, tool.validated_kwargs(args)))
        except ToolValidationError as exc:
            return [
                ToolResult(
                    data={
                        "error": "Invalid measurement batch. No tool executed.",
                        "errors": list(exc.errors),
                    }
                )
                for _ in calls
            ]
        if self.infrastructure_error is not None:
            return [self._unusable_episode_result() for _ in checked]
        results: list[ToolResult | None] = [None] * len(checked)
        try:
            with self.readonly_batch_operation(len(checked)) as admitted_count:
                admitted = checked[:admitted_count]
                if admitted:
                    admitted_calls = [(tool.name, args) for tool, args, _ in admitted]
                    with self._perception.group_text_queries(admitted_calls):
                        for idx, (tool, args, kwargs) in enumerate(admitted):
                            results[idx] = self._invoke_admitted(tool, args, kwargs)
        except ToolCancelled as exc:
            return [
                res
                if res is not None
                else ToolResult(
                    data={
                        "error": str(exc),
                        "code": "tool_cancelled",
                        "interrupted": True,
                    },
                    execution_uncertain=False,
                )
                for res in results
            ]
        for idx, item in enumerate(results):
            if item is None:
                results[idx] = ToolResult(
                    data={
                        "error": "RPent tool-call budget exhausted.",
                        "code": "tool_limit",
                    }
                )
        return [res for res in results if res is not None]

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
                    "step": self._store.latest_step,
                }
            )
        robot = self._adapter
        advanced = robot.env_steps > self._recorded_env_steps
        if "error" in result:
            data: dict[str, Any] = {"status": "error", "error": result["error"]}
        else:
            data = {"status": result.get("status", "ok")}
            if "reason" in result:
                data["reason"] = result["reason"]
        if robot.merge_action_result_fields:
            data.update(result)
            if "error" in result:
                data["status"] = "error"
        else:
            for key in (
                "arm",
                "position_error_m",
                "rotation_error_rad",
                "opening_error",
            ):
                if key in result:
                    data[key] = result[key]
        if "arm" in command:
            data.setdefault("arm", command["arm"])
        data["step"] = self._store.latest_step + int(advanced)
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

    def solved(self) -> bool:
        return self._adapter.native_success()

    def progress(self) -> float | None:
        val = self._adapter.progress()
        return None if val is None else float(val)

    @property
    def truncated(self) -> bool:
        return bool(self._store.latest_snapshot.truncated)

    @property
    def infrastructure_error(self) -> dict[str, Any] | None:
        return self._adapter.infrastructure_error

    @property
    def service_errors(self) -> list[dict[str, Any]]:
        """External perception service errors recorded during this episode."""
        return self._perception.service_errors

    def completion_result(self) -> dict[str, Any] | None:
        if self.infrastructure_error is not None:
            return {"status": "error", "reason": "infrastructure_error"}
        if self.ended:
            return {
                "status": "completed",
                "success": self.solved(),
                "truncated": self.truncated,
            }
        return None

    def episode_status(self) -> dict[str, Any]:
        """Return native episode verdict and fault status for ``RolloutPlanner``."""
        if self.infrastructure_error is not None:
            return {
                "done": True,
                "success": False,
                "truncated": False,
                "progress": None,
                "completion": {"status": "error", "reason": "infrastructure_error"},
                "infrastructure_error": self.infrastructure_error,
                "service_errors": self.service_errors,
            }
        completion = self.completion_result()
        return {
            "done": completion is not None,
            "success": self.solved(),
            "truncated": self.truncated,
            "progress": self.progress(),
            "completion": completion,
            "infrastructure_error": None,
            "service_errors": self.service_errors,
        }

    def _close_owned_sam3_rpc(self) -> None:
        rpc, self._owned_sam3_rpc = self._owned_sam3_rpc, None
        if rpc is not None:
            rpc.close()

    def close(self) -> None:
        if self._episode_closed:
            return
        self._episode_closed = True
        super().close()
        try:
            if self._state is not None and self._store.frames:
                self._state.save("episode.mp4", self._store.frames, step=None, fps=20)
        finally:
            self._close_owned_sam3_rpc()


@contextmanager
def bind_episode(
    adapter: type[RobotAdapter],
    env: Any,
    instructions: Path,
    *,
    init_state_id: int | None,
    max_episode_steps: int,
    sam3_client: Any = None,
    cache: SceneCache | None = None,
    adapter_options: dict[str, Any] | None = None,
    toolkit_type: type[RolloutToolkit] = RolloutToolkit,
    **options: Any,
) -> Iterator[RolloutToolkit]:
    """Create fresh tool history for a reset scene. Drop the scene on an uncertain action."""
    kit = toolkit_type(
        adapter=adapter,
        init_state_id=init_state_id,
        instructions=instructions.read_text(),
        sam3_client=sam3_client,
        runtime_kwargs={
            "env": env,
            "max_episode_steps": max_episode_steps,
            **(adapter_options or {}),
        },
        **options,
    )
    try:
        yield kit
    finally:
        kit.close()
        if cache is not None and kit.infrastructure_error:
            cache.discard()
