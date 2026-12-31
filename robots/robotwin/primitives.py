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

"""RoboTwin primitives built on RLinf environment APIs."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import partial
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from components.models.lingbot.client import LingBotVLAClient
from components.models.lingbot.contracts import MODEL_SPEC
from components.sim.robotwin.contracts import ROBOTWIN_CAMERA_NAMES
from components.sim.robotwin.wam_client import RoboTwinWAMClient
from robots.robotwin.env_client import RoboTwinEnvClient
from rpent.session.env_capture import CapturingEnvClient
from rpent.spatial.orientation import quat_multiply_wxyz
from rpent.tools import Tool, ToolResult, tool
from rpent.tools.dual_arm_qpos import apply_qpos_update, normalize_qpos_updates
from rpent.tools.motion import planned_move_to
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ActionModelRunResult,
    ChunkOutcome,
)
from rpent.tools.robot.capabilities import ActionModelDriver, EpisodeState


def _validate_qpos_gripper(value: float) -> None:
    if not np.isfinite(value):
        raise ValueError("gripper must be finite")


class RoboTwinPrimitives:
    """Compose RoboTwin operations from the RLinf environment API."""

    def __init__(
        self,
        *,
        env: RoboTwinEnvClient,
        model: LingBotVLAClient | RoboTwinWAMClient | None = None,
        seed: int,
        check_cancelled: Callable[[], None],
        seed_mode: str = "exact",
        policy_kind: str = "vla",
        policy_backend: str = "lingbot",
    ):
        if seed_mode != "exact":
            raise ValueError("standard RoboTwin integration requires seed_mode='exact'")
        self.env = env
        self.model = model
        self.policy_kind = policy_kind
        self.policy_backend = policy_backend
        self.seed = int(seed)
        self._check_cancelled = check_cancelled
        self.policy_actions = 0
        self.native_actions = 0
        self._recording = False
        self._frames: list[np.ndarray] = []

    def start_recording(self) -> None:
        self._recording = True
        self._frames = []

    def record_frame(self, rgb: Any) -> None:
        self._frames.append(np.ascontiguousarray(np.asarray(rgb)))

    def recorded_frame_count(self) -> int:
        return len(self._frames)

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._recording = False
        self._frames = []
        return frames

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self._frames[int(start) :])

    def reset(
        self,
        *,
        instruction: str | None = None,
        feasibility_precheck: bool = True,
    ) -> dict[str, Any]:
        """Reset the RoboTwin episode and return the native info plus success."""
        del instruction, feasibility_precheck
        _, info = self.env.reset()
        if self.policy_kind == "wam":
            self.model.reset()
        return {**info, "success": True}

    @staticmethod
    def _completion(
        *, requested: int, executed: int, status: dict[str, Any]
    ) -> dict[str, Any]:
        step_lim = status.get("step_lim")
        budget_exhausted = step_lim is not None and int(
            status.get("take_action_cnt", 0)
        ) >= int(step_lim)
        completed = executed == requested
        if status.get("eval_success") is True:
            stop_reason = "native_success"
        elif budget_exhausted:
            stop_reason = "budget_exhausted"
        elif completed:
            stop_reason = "completed"
        else:
            stop_reason = "runtime_failure"
        return {
            "completed": completed,
            "requested_steps": requested,
            "executed_steps": executed,
            "stop_reason": stop_reason,
        }

    def _build_lingbot_observation(self) -> dict[str, Any]:
        """Assemble the rgb-only observation the LingBot policy infers on."""
        views = {}
        for camera_name in ROBOTWIN_CAMERA_NAMES:
            views[camera_name] = {
                "rgb": np.asarray(self.env.render_camera(camera_name))
            }
        return {
            "views": views,
            "robot_state": self.env.last_info["robot_state"],
            "task_language": self.env.get_task_language(),
        }

    def apply_qpos_updates(
        self,
        updates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compose qpos waypoint actions from the latest robot state."""
        if self.env.terminated or self.env.truncated:
            raise RuntimeError("RoboTwin common episode is terminal; reset is required")
        validated = normalize_qpos_updates(
            updates, validate_gripper=_validate_qpos_gripper
        )
        executed = 0
        episode_status: dict[str, Any] | None = None
        for update in validated:
            self._check_cancelled()
            state = self.env.last_info["robot_state"]
            qpos_target14 = np.asarray(state.get("qpos_target14"), dtype=np.float64)
            if qpos_target14.shape != (14,) or not np.isfinite(qpos_target14).all():
                raise ValueError(
                    "RoboTwin robot_state.qpos_target14 must be finite and have shape (14,)"
                )
            action = qpos_target14.copy()
            apply_qpos_update(action, update)
            obs, _, _, _, info = self.env.step(action, action_type="qpos")
            count = int(info.get("executed_actions", 0))
            executed += count
            self.native_actions += count
            if self._recording and isinstance(obs, dict) and "main_images" in obs:
                self.record_frame(obs["main_images"])
            episode_status = info["episode_status"]
            if self.env.terminated or self.env.truncated:
                break
        if episode_status is None:
            raise RuntimeError("RoboTwin qpos composition executed no updates")
        return {
            "action_type": "qpos",
            "requested_actions": len(validated),
            "executed_actions": executed,
            "episode_status": episode_status,
        }

    def execute_action(
        self, values: list[float], action_type: str | None = None
    ) -> ToolResult:
        """Execute one native qpos or end-effector waypoint."""
        if action_type is None:
            action_type = next(iter(self.env.action_specs))
        action = self.env.validate_action(values, action_type=action_type)
        self._check_cancelled()
        obs, _, _, _, info = self.env.step(action, action_type=action_type)
        if self._recording and isinstance(obs, dict) and "main_images" in obs:
            self.record_frame(obs["main_images"])
        executed = int(info.get("executed_actions", 0))
        self.native_actions += executed
        return ToolResult(
            data={
                **self._completion(
                    requested=1, executed=executed, status=info["episode_status"]
                ),
                "action_type": action_type,
                "episode_status": info["episode_status"],
            }
        )

    def _read_pose(self, arm: Literal["left", "right"]) -> np.ndarray:
        return np.asarray(
            self.env.last_info["robot_state"][f"{arm}_eef_pose"], dtype=np.float64
        )

    def _execute_path(
        self,
        waypoints: np.ndarray,
        *,
        arm: Literal["left", "right"],
        gripper: float | None,
    ) -> tuple[ToolResult, bool]:
        execution = self.apply_qpos_updates(
            [{"arm": arm, "arm_qpos": q, "gripper": gripper} for q in waypoints]
        )
        execution.update(
            self._completion(
                requested=len(waypoints),
                executed=execution["executed_actions"],
                status=execution["episode_status"],
            ),
            success=True,
        )
        return ToolResult(data=execution), self.env.terminated or self.env.truncated

    @tool
    def move_to(
        self,
        *,
        arm: Literal["left", "right"],
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        quat: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None,
        gripper: float | None = None,
        substeps: Annotated[int, Field(ge=0, json_schema_extra={"default": 25})] = 25,
    ) -> ToolResult:
        """Plan and move one arm to a world-frame xyz and wxyz orientation. The native planner returns qpos waypoints executed with fresh state."""
        if arm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

        result = planned_move_to(
            xyz,
            quat,
            substeps=substeps,
            read_pose=partial(self._read_pose, arm),
            plan_path=partial(self.env.plan_arm_path, arm),
            execute_path=partial(self._execute_path, arm=arm, gripper=gripper),
            check_cancelled=self._check_cancelled,
        )
        if result.data["move_status"] == "plan_failed":
            result.data["hint"] = "target may be unreachable or in collision"
        if "feedback_error" in result.data:
            result.data.update(final_eef_xyz=None, final_dist_m=None)
        return result

    @tool
    def rotate_wrist(
        self,
        *,
        arm: Literal["left", "right"],
        delta_yaw_deg: float,
        gripper: float | None = None,
        substeps: Annotated[int, Field(ge=0, json_schema_extra={"default": 25})] = 25,
    ) -> ToolResult:
        """Rotate one EEF about world Z by a relative angle in degrees."""
        state = self.env.last_info["robot_state"]
        key = "left_eef_pose" if arm == "left" else "right_eef_pose"
        pose = np.asarray(state[key], dtype=np.float64)
        yaw = np.deg2rad(float(delta_yaw_deg))
        world_z = np.asarray([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        result = self.move_to(
            arm=arm,
            xyz=pose[:3].tolist(),
            quat=quat_multiply_wxyz(world_z, pose[3:]).tolist(),
            gripper=gripper,
            substeps=substeps,
        )
        result.data["requested_delta_yaw_deg"] = float(delta_yaw_deg)
        return result

    @tool
    def set_gripper(
        self,
        *,
        arm: Literal["left", "right"],
        val: Annotated[float, Field(ge=0, le=1)],
        steps: Annotated[int, Field(ge=1, json_schema_extra={"default": 10})] = 10,
    ) -> ToolResult:
        """Linearly move one normalized gripper to val over 10 actions."""
        if int(steps) < 1:
            raise ValueError("steps must be at least 1")
        self._check_cancelled()
        state = self.env.last_info["robot_state"]
        current = float(state[f"{arm}_gripper"])
        step_count = int(steps)
        target = float(val)
        values = [
            current + (target - current) * index / step_count
            for index in range(1, step_count + 1)
        ]
        updates = [{"arm": arm, "gripper": float(value)} for value in values]
        execution = self.apply_qpos_updates(updates)
        executed = int(execution.get("executed_actions", 0))
        self._check_cancelled()
        status = execution["episode_status"]
        now = self.env.last_info["robot_state"]
        return ToolResult(
            data={
                **execution,
                **self._completion(
                    requested=len(updates), executed=executed, status=status
                ),
                "success": True,
                "gripper_val": float(now[f"{arm}_gripper"]),
            }
        )

    @tool
    def release(
        self,
        *,
        arm: Literal["left", "right"],
        val: Annotated[float, Field(json_schema_extra={"default": 1.0})] = 1.0,
        steps: Annotated[int, Field(ge=1, json_schema_extra={"default": 10})] = 10,
    ) -> ToolResult:
        """Open one gripper to 1.0 over 10 native actions."""
        return self.set_gripper(
            arm=arm,
            val=val,
            steps=steps,
        )

    def status(self) -> dict[str, Any]:
        """Return the native episode status plus action counters."""
        return {
            **self.env.last_info["episode_status"],
            "policy_actions": self.policy_actions,
            "native_actions": self.native_actions,
        }

    @tool(readonly=True)
    def finish(self, *, status: str, summary: str) -> ToolResult:
        """Stop the run. A fresh native status query is authoritative; requesting success cannot override TASK_ENV.eval_success."""
        requested_success = status.lower() == "success"
        try:
            native = self.status()
        except Exception as error:  # The terminal tool must still stop the Planner.
            return ToolResult(
                data={
                    "_finish": True,
                    "status": "error",
                    "summary": summary,
                    "requested_status": status,
                    "requested_success": requested_success,
                    "runtime_error": f"{type(error).__name__}: {error}",
                }
            )
        verified_success = native.get("eval_success") is True
        reported_status = (
            "success"
            if verified_success
            else ("failure" if requested_success else status)
        )
        return ToolResult(
            data={
                "_finish": True,
                "status": reported_status,
                "summary": summary,
                "requested_success": requested_success,
                "success": verified_success,
                "episode_status": native,
            }
        )


class _LingBotActArgs(BaseModel):
    use_length: Literal[50] = Field(
        default=50,
        description="Number of actions executed per predicted chunk (fixed at 50).",
        json_schema_extra={"default": 50, "const": 50},
    )
    prompt: str | None = Field(
        default=None,
        description="Optional prompt recorded in the tool result but never sent to the policy.",
    )


class _WamActArgs(BaseModel):
    prompt: (
        Annotated[
            str,
            Field(
                min_length=1,
                description="Concrete instruction for this call; omit or null for the native task.",
            ),
        ]
        | None
    ) = None

    @field_validator("prompt")
    @classmethod
    def _require_non_blank_prompt(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("prompt must be a non-empty instruction or null")
        return value


def _decode_lingbot_actions(prediction: Any) -> np.ndarray | Sequence[Any]:
    return prediction[: MODEL_SPEC.use_length]


class RoboTwinActionModelDriver:
    """ActionModelDriver adapter shared by LingBot-VLA and RoboTwin WAM policies."""

    def __init__(
        self,
        primitives: RoboTwinPrimitives,
        *,
        action_type: str | None = None,
        override_prompt: bool | None = None,
    ) -> None:
        self._primitives = primitives
        is_wam = primitives.policy_kind == "wam"
        if action_type is None:
            if is_wam:
                if primitives.model is None:
                    raise ValueError("WAM action model driver requires a model client")
                action_type = primitives.model.action_type
            else:
                action_type = "ee"
        self._action_type = action_type
        self._override_prompt = is_wam if override_prompt is None else override_prompt
        self._call_prompt: str | None = None
        self._last_native_prompt: str | None = None
        self._requested_steps = 0
        self._fixed_requested_steps: int | None = None

    @contextmanager
    def begin_call(
        self,
        *,
        prompt: str | None = None,
        requested_steps: int | None = None,
    ) -> Iterator[None]:
        """Scope per-invocation accounting fields and clear them on exit."""
        self._call_prompt = prompt
        self._last_native_prompt = None
        self._requested_steps = 0 if requested_steps is None else requested_steps
        self._fixed_requested_steps = requested_steps
        try:
            yield
        finally:
            self._call_prompt = None
            self._last_native_prompt = None
            self._requested_steps = 0
            self._fixed_requested_steps = None

    def prepare_observation(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Build a fresh policy observation, applying prompt override when enabled."""
        if "prompt" in params:
            self._call_prompt = params.get("prompt")
        observation = self.get_policy_observation()
        prompt = self._call_prompt
        if self._override_prompt and prompt is not None:
            observation["task_language"] = prompt
        self._last_native_prompt = observation["task_language"]
        return observation

    def get_policy_observation(self) -> dict[str, Any]:
        """Build a fresh RGB-only observation for LingBot or WAM inference."""
        primitives = self._primitives
        observation = primitives._build_lingbot_observation()
        if (
            primitives.policy_kind == "wam"
            and primitives.model is not None
            and primitives.model.history_length
        ):
            observation["qpos_history"] = primitives.env.qpos_history
        return observation

    def prediction_scope(self, model_input: Any) -> AbstractContextManager[Any]:
        """Wrap live inference and execution in env capture when recording trajectories."""
        env = self._primitives.env
        if isinstance(env, CapturingEnvClient):
            prompt = (
                model_input["task_language"]
                if isinstance(model_input, Mapping) and "task_language" in model_input
                else self._last_native_prompt
            )
            return env.prediction(prompt)
        return nullcontext()

    def execute_action_chunk(self, actions: Sequence[Any] | np.ndarray) -> ChunkOutcome:
        """Execute one decoded action chunk via a single env.chunk_step RPC."""
        primitives = self._primitives
        if self._fixed_requested_steps is None:
            self._requested_steps += len(actions)
        payload, _, _, _, info = primitives.env.chunk_step(
            actions,
            action_type=self._action_type,
            return_all_frames=primitives._recording
            and primitives.env.execution_capabilities.get("chunk_step_all_frames")
            is True,
        )
        if primitives._recording and isinstance(payload, dict) and "frames" in payload:
            for frame in payload["frames"]:
                primitives.record_frame(frame["observation"]["head_camera"]["rgb"])
        count = int(info.get("executed_actions", 0))
        primitives.policy_actions += count
        primitives.native_actions += count
        state = self.episode_state()
        return ChunkOutcome(
            steps_executed=count,
            terminated=state.terminated,
            truncated=state.truncated,
        )

    def episode_state(self) -> EpisodeState:
        """Map RoboTwin episode_status flags onto EpisodeState."""
        status = self._primitives.env.last_info["episode_status"]
        step_lim = status.get("step_lim")
        budget_exhausted = step_lim is not None and int(
            status.get("take_action_cnt", 0)
        ) >= int(step_lim)
        return EpisodeState(
            terminated=status.get("eval_success") is True,
            truncated=budget_exhausted,
        )

    def format_result(self, result: ActionModelRunResult) -> dict[str, Any]:
        """Format ActionModelRunResult using RoboTwin's tool payload fields."""
        status = self._primitives.env.last_info["episode_status"]
        requested = (
            self._fixed_requested_steps
            if self._fixed_requested_steps is not None
            else self._requested_steps
        )
        prompt = self._call_prompt
        return {
            **self._primitives._completion(
                requested=requested,
                executed=result.steps_executed,
                status=status,
            ),
            "success": True,
            "prompt": self._last_native_prompt,
            "agent_prompt_ignored": prompt is not None and not self._override_prompt,
            "ignored_agent_prompt": prompt if not self._override_prompt else None,
            "episode_status": status,
        }


class _RoboTwinActionModelProvider(ActionModelProvider):
    """ActionModelProvider that scopes per-call RoboTwin driver accounting."""

    def __init__(
        self,
        *,
        driver: RoboTwinActionModelDriver,
        fixed_chunk_length: int | None,
        **kwargs: Any,
    ) -> None:
        self._robotwin_driver = driver
        self._fixed_chunk_length = fixed_chunk_length
        super().__init__(driver=driver, **kwargs)

    def tools(self) -> tuple[Tool, ...]:
        (base_tool,) = super().tools()

        def _dispatch_scoped(**kwargs: Any) -> ToolResult:
            raw_chunks = kwargs.get("max_chunks")
            max_chunks = self._max_chunks_default if raw_chunks is None else raw_chunks
            requested_steps = (
                max_chunks * self._fixed_chunk_length
                if self._fixed_chunk_length is not None
                and isinstance(max_chunks, int)
                and not isinstance(max_chunks, bool)
                else None
            )
            with self._robotwin_driver.begin_call(
                prompt=kwargs.get("prompt"),
                requested_steps=requested_steps,
            ):
                return base_tool.handler(**kwargs)

        return (base_tool.with_handler(_dispatch_scoped),)


def build_action_model_provider(
    primitives: RoboTwinPrimitives,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> ActionModelProvider:
    """Build the RoboTwin ActionModelProvider for the active LingBot or WAM model."""
    if primitives.model is None:
        raise ValueError("RoboTwin action model provider requires a model client")
    cancel = primitives._check_cancelled if check_cancelled is None else check_cancelled
    if primitives.policy_kind == "wam":
        driver = RoboTwinActionModelDriver(
            primitives,
            action_type=primitives.model.action_type,
            override_prompt=True,
        )

        def _prepare_wam(
            _driver: ActionModelDriver, params: Mapping[str, Any]
        ) -> dict[str, Any]:
            return driver.prepare_observation(params)

        return _RoboTwinActionModelProvider(
            driver=driver,
            model=primitives.model,
            tool_name="wam_act",
            check_cancelled=cancel,
            namespace="robotwin.wam",
            description=(
                "Execute bounded action chunks from the selected WAM on current observations. "
                "Omit prompt for the native task, or supply a subtask for this call. "
                "Inspect the resulting state before continuing; predictions do not establish task success."
            ),
            max_chunks_default=1,
            max_chunks_cap=4,
            extra_args=_WamActArgs,
            prepare_input=_prepare_wam,
            chunk_context=driver.prediction_scope,
            format_result=driver.format_result,
            fixed_chunk_length=None,
            preserve_result=False,
        )

    driver = RoboTwinActionModelDriver(
        primitives,
        action_type="ee",
        override_prompt=False,
    )

    def _prepare_lingbot(
        _driver: ActionModelDriver, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        return driver.prepare_observation(params)

    return _RoboTwinActionModelProvider(
        driver=driver,
        model=primitives.model,
        tool_name="lingbot_act",
        check_cancelled=cancel,
        namespace="robotwin.lingbot",
        description=(
            "Run LingBot-VLA eef16 actions using the native task instruction. "
            "The optional prompt is recorded but never sent to the policy."
        ),
        max_chunks_default=4,
        extra_args=_LingBotActArgs,
        prepare_input=_prepare_lingbot,
        decode_actions=_decode_lingbot_actions,
        chunk_context=driver.prediction_scope,
        format_result=driver.format_result,
        fixed_chunk_length=MODEL_SPEC.use_length,
        preserve_result=False,
    )
