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

"""LIBERO scripted and model-based tool implementation."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from components.models.molmo.client import MolmoClient
from components.models.sam3.client import Sam3Client
from robots.libero.env_client import LiberoEnvClient
from rpent.session import EnvState, StepRecord
from rpent.session.env_capture import CapturingEnvClient
from rpent.spatial.orientation import (
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)
from rpent.spatial.projection import world_from_depth
from rpent.tools import Tool, ToolResult, tool
from rpent.tools.media import recorded_image
from rpent.tools.motion import positive_finite, servo_move_to
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ActionModelRunResult,
    run_action_model,
)
from rpent.tools.robot.capabilities import (
    ActionModelDriver,
    ChunkOutcome,
    EpisodeState,
)
from rpent.tools.world_coordinates import validate_world_map
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from components.sim.libero.wam_client import LiberoWAMClient
    from rpent.components.models.client import BaseVLAClient

logger = get_logger("libero_tools")

# With OSC's 0.5 rad/action scale, dividing by 0.10 gives movement tools
# 5x gain before saturation. At unit gain, large turns can exceed the
# planner's step budget.
_MOVE_ROTATION_DIVISOR = 0.10


def _normalize_xyz(xyz):
    """Coerce an LLM-supplied xyz into a length-3 list[float]."""
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        raise ValueError(
            'xyz must be a JSON array of three numbers, e.g. "xyz":[-0.05,0,0.3]'
        )
    return [float(v) for v in xyz]


def _gripper_command(gripper: float | Literal["hold"]) -> float:
    """Resolve a LIBERO gripper command; zero preserves actuator preload."""
    if gripper == "hold":
        return 0.0
    command = -1.0 if gripper is None else float(gripper)
    if not np.isfinite(command):
        raise ValueError(f"gripper must be finite, got {gripper!r}")
    return command


def _effective_step_clip(
    distance: float, step_clip: float, coarse_step_clip: float | None
) -> float:
    """Interpolate from the fine cap at 1.5 cm to the coarse cap at 4.5 cm."""
    if coarse_step_clip is None or coarse_step_clip <= step_clip:
        return step_clip
    fraction = float(np.clip((distance - 0.015) / 0.03, 0.0, 1.0))
    return step_clip + fraction * (coarse_step_clip - step_clip)


def _native_pitch_yaw(matrix: np.ndarray) -> tuple[float, float]:
    """Return LIBERO wrist pitch and world-Z yaw from an orientation matrix."""
    return (
        float(np.arctan2(matrix[1, 2], -matrix[2, 2])),
        float(np.arctan2(matrix[1, 0], matrix[0, 0])),
    )


class _WamActArgs(BaseModel):
    prompt: Annotated[str, Field(min_length=1)] | None = Field(
        default=None,
        description="Concrete instruction for this call; omit or null for the native task.",
    )

    @field_validator("prompt")
    @classmethod
    def _reject_blank_prompt(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("prompt must be a non-empty instruction or null")
        return value


class _Pi0PickArgs(BaseModel):
    prompt: str = Field(description="Pi0 prompt (e.g. 'pick up the akita black bowl').")
    lift_thresh: float = Field(
        default=0.05,
        description="EEF post-descent ascent threshold for success, m (default 0.05)",
    )
    gripper_closed_thresh: float = Field(
        default=0.06,
        description="Finger-separation closed threshold (default 0.06)",
    )
    gripper_open_thresh: float = Field(
        default=0.0,
        description="Minimum finger separation accepted as a held object (default 0.0)",
    )
    descent_thresh: float = Field(
        default=0.1,
        description="Required descent before lift detection, m (default 0.10)",
    )


class _Pi0DoubledArgs(BaseModel):
    prompt: str = Field(description="Contact-skill prompt, e.g. 'turn on the stove'.")


@dataclass
class _Pi0PickTracker:
    """Tracks descent, post-descent ascent, and gripper closure for ``pi0_pick``."""

    start_z: float
    peak_z: float
    min_z: float
    post_min_peak_z: float
    min_grip: float
    last_grip: float
    lift_thresh: float
    gripper_closed_thresh: float
    gripper_open_thresh: float
    descent_thresh: float
    descent_done: bool = False
    grasp_detected: bool = False

    @classmethod
    def from_primitives(
        cls,
        primitives: LiberoPrimitives,
        *,
        lift_thresh: float,
        gripper_closed_thresh: float,
        gripper_open_thresh: float,
        descent_thresh: float,
    ) -> _Pi0PickTracker:
        start_z = primitives._last_obs_eef_z
        start_grip = primitives._last_obs_gripper
        return cls(
            start_z=start_z,
            peak_z=start_z,
            min_z=start_z,
            post_min_peak_z=start_z,
            min_grip=start_grip,
            last_grip=start_grip,
            lift_thresh=lift_thresh,
            gripper_closed_thresh=gripper_closed_thresh,
            gripper_open_thresh=gripper_open_thresh,
            descent_thresh=descent_thresh,
        )

    def update(self, *, z: float, grip: float) -> tuple[bool, str | None]:
        """Update lift/descent/gripper diagnostics after one chunk."""
        self.peak_z = max(self.peak_z, z)
        if z < self.min_z:
            self.min_z = z
            self.post_min_peak_z = z  # reset after a new deeper min
        else:
            self.post_min_peak_z = max(self.post_min_peak_z, z)
        if (self.start_z - self.min_z) >= self.descent_thresh:
            self.descent_done = True
        self.min_grip = min(self.min_grip, grip)
        self.last_grip = grip
        ascended = (self.post_min_peak_z - self.min_z) >= self.lift_thresh
        closed = self.gripper_open_thresh <= grip < self.gripper_closed_thresh
        if self.descent_done and ascended and closed:
            self.grasp_detected = True
            return True, "grasp_detected"
        return False, None


@dataclass
class _ActionCallMeta:
    """Per-call metadata scoped around one ``ActionModelProvider`` dispatch."""

    instruction: str
    max_chunks: int
    pick_tracker: _Pi0PickTracker | None = None


class _ScopedActionModelProvider(ActionModelProvider):
    """ActionModelProvider binding per-call tracking context around dispatch."""

    def __init__(
        self,
        *,
        on_call: Callable[[Mapping[str, Any]], AbstractContextManager[Any]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._on_call = on_call

    def _dispatch(self, **kwargs: Any) -> ToolResult:
        with self._on_call(kwargs):
            return super()._dispatch(**kwargs)


class LiberoActionModelDriver:
    """ActionModelDriver adapter shared by LIBERO WAM and OpenPI tools."""

    def __init__(self, primitives: LiberoPrimitives) -> None:
        self._primitives = primitives
        self._active_call: ContextVar[_ActionCallMeta | None] = ContextVar(
            f"libero_action_call_{id(self)}", default=None
        )

    @contextmanager
    def call_scope(self, meta: _ActionCallMeta):
        """Bind per-call metadata and pick-tracker state for one rollout."""
        token = self._active_call.set(meta)
        try:
            yield meta
        finally:
            self._active_call.reset(token)

    def current_call(self) -> _ActionCallMeta | None:
        """Return active per-call metadata when inside :meth:`call_scope`."""
        return self._active_call.get()

    def get_policy_observation(self) -> dict[str, Any]:
        """Return a shallow copy of the latest policy observation."""
        primitives = self._primitives
        raw = (
            primitives.env.raw_obs()
            if primitives.policy_kind == "wam"
            else primitives._last_obs
        )
        obs = raw.copy()
        obs.setdefault("extra_view_images", None)
        return obs

    def prediction_scope(self, model_input: Any) -> AbstractContextManager[Any]:
        """Wrap one chunk's predict/decode/step in env capture when active."""
        env = self._primitives.env
        if isinstance(env, CapturingEnvClient):
            return env.prediction(str(model_input["task_descriptions"]))
        return nullcontext()

    def execute_action_chunk(self, actions: Sequence[Any] | np.ndarray) -> ChunkOutcome:
        """Execute one predicted action chunk, record frames, and check early stop."""
        primitives = self._primitives
        all_frames = primitives._recording
        chunk_obs, *_ = primitives.env.chunk_step(
            actions, return_all_frames=True if all_frames else None
        )
        if not all_frames:
            primitives.set_obs(
                chunk_obs[-1] if primitives.env.return_all_frames else chunk_obs
            )
        else:
            primitives.set_obs(chunk_obs[-1])
            for obs in chunk_obs:
                primitives.record_frame(obs)

        stopped = False
        stop_detail: str | None = None
        meta = self._active_call.get()
        if meta is not None and meta.pick_tracker is not None:
            stopped, stop_detail = meta.pick_tracker.update(
                z=primitives._last_obs_eef_z,
                grip=primitives._last_obs_gripper,
            )
        state = self.episode_state()
        return ChunkOutcome(
            steps_executed=len(actions),
            terminated=state.terminated,
            truncated=state.truncated,
            stopped=stopped,
            stop_detail=stop_detail,
        )

    def episode_state(self) -> EpisodeState:
        """Return the current environment termination and truncation flags."""
        return EpisodeState(
            terminated=bool(self._primitives.env.terminated),
            truncated=bool(self._primitives.env.truncated),
        )


class LiberoPrimitives:
    """Wraps a single-env LIBERO-shaped env + action model with primitive-
    level methods.

    ``pi0_pick`` and ``pi0_doubled`` pass a sub-instruction to the policy.
    ``move_to`` and friends are scripted (no VLM
    call) and drive the underlying OSC controller directly.
    """

    def __init__(
        self,
        env: LiberoEnvClient | CapturingEnvClient,
        model: BaseVLAClient | LiberoWAMClient | None,
        sam3_client: Sam3Client,
        check_cancelled: Callable[[], None],
        molmo_client: MolmoClient | None = None,
        policy_kind: str | None = "vla",
    ):
        self.env = env
        self.model = model
        self.policy_kind = policy_kind
        self._sam3_client = sam3_client
        self._segment_index_lock = threading.Lock()
        self._segment_index = 0
        #: Only a Flash Mode replay reads this; other runs never start Molmo.
        self.molmo_client = molmo_client
        self._check_cancelled = check_cancelled
        self._last_obs = None
        self._last_obs_eef_pos = None
        self._last_obs_eef_z = None
        self._last_obs_gripper = None
        # Per-env-step frame buffer for diagnostic video rendering.
        # Toggled via start_recording() / stop_recording().
        self._recording = False
        self._frames = []
        self._action_driver = LiberoActionModelDriver(self)

    def start_recording(self):
        self._recording = True
        self._frames = []

    def record_frame(self, obs):
        """Append one agentview frame extracted from ``obs`` to the buffer."""
        self._frames.append(np.ascontiguousarray(np.asarray(obs["main_images"])))

    def recorded_frame_count(self) -> int:
        return len(self._frames)

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._recording = False
        self._frames = []
        return frames

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self._frames[int(start) :])

    def set_obs(self, obs):
        self._last_obs = obs
        states_arr = np.asarray(obs["states"])
        self._last_obs_eef_pos = np.asarray(states_arr[:3], dtype=np.float32)
        self._last_obs_eef_z = float(self._last_obs_eef_pos[2])
        # robosuite 2f85: qpos[6] in [~0, ~0.04], qpos[7] in [~-0.04, ~0].
        # Use |qpos[6]| + |qpos[7]| ≈ finger separation proxy.
        # When open ≈ 0.08; when closed ≈ 0.
        gp = np.asarray(states_arr[6:8], dtype=np.float32)
        self._last_obs_gripper = float(abs(gp[0]) + abs(gp[1]))

    def reset(self):
        obs, info = self.env.reset()
        if self.policy_kind == "wam":
            self.model.reset()
        self.set_obs(obs)
        return self._last_obs, info

    def _step_env(self, action) -> None:
        """Execute one env action between cancellation checkpoints."""
        self._check_cancelled()
        obs, *_ = self.env.step(action)
        self.set_obs(obs)
        if self._recording:
            self.record_frame(obs)

    def execute_action(self, values: list[float]) -> ToolResult:
        """Execute one native action and refresh observations and recording."""
        action = self.env.validate_action(values)
        self._step_env(action)
        return ToolResult(data={"executed_steps": 1})

    def reset_episode(self, reason: str = "") -> dict:
        """Restart an episode and return an explore-tool-compatible result."""
        self.reset()
        return {
            "action": "reset",
            "reason": reason,
            "libero_terminated": self.env.terminated or self.env.truncated,
        }

    def _prepare_wam_input(
        self, driver: ActionModelDriver, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        obs = driver.get_policy_observation()
        prompt = params.get("prompt")
        obs["task_descriptions"] = (
            self._last_obs["task_descriptions"] if prompt is None else prompt
        )
        return obs

    def _prepare_vla_input(
        self, driver: ActionModelDriver, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        obs = driver.get_policy_observation()
        obs["task_descriptions"] = str(params["prompt"])
        return obs

    def _format_wam_result(self, result: ActionModelRunResult) -> dict[str, Any]:
        data: dict[str, Any] = {
            "model": self.model.wam.model_meta["backend"],
            "chunks": result.chunks_executed,
            "chunks_executed": result.chunks_executed,
            "steps_executed": result.steps_executed,
            "success": result.terminated,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "stop_reason": result.stop_reason,
        }
        if result.stop_detail is not None:
            data["stop_detail"] = result.stop_detail
        return data

    def _format_pi0_pick_result(self, result: ActionModelRunResult) -> dict[str, Any]:
        meta = self._action_driver.current_call()
        assert meta is not None and meta.pick_tracker is not None
        tracker = meta.pick_tracker
        success = tracker.grasp_detected or result.terminated
        data: dict[str, Any] = {
            "name": "pick",
            "instruction": meta.instruction,
            "success": success,
            "chunks_used": result.chunks_executed,
            "chunks_executed": result.chunks_executed,
            "steps_executed": result.steps_executed,
            "max_chunks": meta.max_chunks,
            "peak_lift_m": tracker.post_min_peak_z - tracker.min_z,
            "min_gripper_opening": tracker.min_grip,
            "final_gripper_opening": tracker.last_grip,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "stop_reason": result.stop_reason,
            "diagnostics": {
                "start_eef_z": round(tracker.start_z, 4),
                "peak_eef_z": round(tracker.peak_z, 4),
                "min_eef_z": round(tracker.min_z, 4),
                "post_min_peak_z": round(tracker.post_min_peak_z, 4),
                "descent_m": round(tracker.start_z - tracker.min_z, 4),
                "post_min_ascent_m": round(tracker.post_min_peak_z - tracker.min_z, 4),
                "descent_done": tracker.descent_done,
                "lift_thresh": tracker.lift_thresh,
                "gripper_closed_thresh": tracker.gripper_closed_thresh,
                "gripper_open_thresh": tracker.gripper_open_thresh,
                "descent_thresh": tracker.descent_thresh,
            },
        }
        if result.stop_detail is not None:
            data["stop_detail"] = result.stop_detail
        return data

    def _format_pi0_doubled_result(
        self, result: ActionModelRunResult
    ) -> dict[str, Any]:
        meta = self._action_driver.current_call()
        assert meta is not None
        task_success = result.terminated
        data: dict[str, Any] = {
            "name": "pi0_doubled",
            "instruction": meta.instruction,
            "success": task_success,
            "task_success": task_success,
            "contact_skill_executed": result.chunks_executed > 0,
            "chunks_used": result.chunks_executed,
            "chunks_executed": result.chunks_executed,
            "steps_executed": result.steps_executed,
            "max_chunks": meta.max_chunks,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "stop_reason": result.stop_reason,
            "diagnostics": {
                "mode": "contact_skill_success_by_termination",
                "success_meaning": (
                    "`success` mirrors official LIBERO task termination only; "
                    "for intermediate contact skills, inspect image/state evidence."
                ),
            },
        }
        if result.stop_detail is not None:
            data["stop_detail"] = result.stop_detail
        return data

    def _make_wam_provider(self) -> ActionModelProvider:
        return ActionModelProvider(
            driver=self._action_driver,
            model=self.model,
            tool_name="wam_act",
            check_cancelled=lambda: self._check_cancelled(),
            namespace="libero.wam",
            description=(
                "Execute bounded WAM action chunks on current observations. Omit "
                "prompt for the native task, or supply a subtask for this call. "
                "Inspect the resulting state before continuing; predictions do not "
                "establish task success. Episode termination prevents the next chunk, "
                "not remaining actions within the current chunk."
            ),
            max_chunks_default=1,
            max_chunks_cap=4,
            extra_args=_WamActArgs,
            prepare_input=self._prepare_wam_input,
            chunk_context=self._action_driver.prediction_scope,
            format_result=self._format_wam_result,
            preserve_result=False,
        )

    def _make_pi0_pick_provider(self) -> ActionModelProvider:
        def _on_call(kwargs: Mapping[str, Any]) -> AbstractContextManager[Any]:
            tracker = _Pi0PickTracker.from_primitives(
                self,
                lift_thresh=kwargs.get("lift_thresh", 0.05),
                gripper_closed_thresh=kwargs.get("gripper_closed_thresh", 0.06),
                gripper_open_thresh=kwargs.get("gripper_open_thresh", 0.0),
                descent_thresh=kwargs.get("descent_thresh", 0.1),
            )
            max_chunks = kwargs.get("max_chunks", 24)
            return self._action_driver.call_scope(
                _ActionCallMeta(
                    instruction=str(kwargs.get("prompt", "")),
                    max_chunks=24 if max_chunks is None else max_chunks,
                    pick_tracker=tracker,
                )
            )

        return _ScopedActionModelProvider(
            on_call=_on_call,
            driver=self._action_driver,
            model=self.model,
            tool_name="pi0_pick",
            check_cancelled=lambda: self._check_cancelled(),
            namespace="libero.vla",
            description=(
                "Pi0.5 closed-loop pick. Use it for the grasp; YOU then do every "
                "move_to and release. Use modest max_chunks and verify the grasp "
                "from EEF lift, gripper closure, and available images."
            ),
            max_chunks_default=24,
            max_chunks_cap=24,
            extra_args=_Pi0PickArgs,
            prepare_input=self._prepare_vla_input,
            chunk_context=self._action_driver.prediction_scope,
            format_result=self._format_pi0_pick_result,
            preserve_result=False,
        )

    def _make_pi0_doubled_provider(self) -> ActionModelProvider:
        def _on_call(kwargs: Mapping[str, Any]) -> AbstractContextManager[Any]:
            max_chunks = kwargs.get("max_chunks", 20)
            return self._action_driver.call_scope(
                _ActionCallMeta(
                    instruction=str(kwargs.get("prompt", "")),
                    max_chunks=20 if max_chunks is None else max_chunks,
                )
            )

        return _ScopedActionModelProvider(
            on_call=_on_call,
            driver=self._action_driver,
            model=self.model,
            tool_name="pi0_doubled",
            check_cancelled=lambda: self._check_cancelled(),
            namespace="libero.vla",
            description=(
                "Pi0.5 closed-loop contact skill for non-pick interactions "
                "(e.g. stove/knob/button/short push). Returned success/task_success "
                "only mirrors official termination; for intermediate contact skills, "
                "success=false does not necessarily mean the contact interaction "
                "failed. Inspect image/state evidence. Do not use it as a general "
                "pick/place shortcut."
            ),
            max_chunks_default=20,
            max_chunks_cap=20,
            extra_args=_Pi0DoubledArgs,
            prepare_input=self._prepare_vla_input,
            chunk_context=self._action_driver.prediction_scope,
            format_result=self._format_pi0_doubled_result,
            preserve_result=False,
        )

    def action_model_providers(self) -> tuple[ActionModelProvider, ...]:
        """Return the ``ActionModelProvider`` instances for this policy kind."""
        if self.policy_kind == "wam":
            return (self._make_wam_provider(),)
        if self.policy_kind is None:
            return ()
        return (self._make_pi0_pick_provider(), self._make_pi0_doubled_provider())

    def _vlm_chunk(self, instruction: str, *, raw_obs: dict | None = None):
        """Predict and execute one action chunk via :func:`run_action_model`."""
        driver = self._action_driver

        def _prepare() -> dict[str, Any]:
            obs = driver.get_policy_observation() if raw_obs is None else raw_obs.copy()
            obs["task_descriptions"] = instruction
            obs.setdefault("extra_view_images", None)
            return obs

        run_action_model(
            prepare_input=_prepare,
            predict=self.model.predict,
            execute_actions=driver.execute_action_chunk,
            max_chunks=1,
            episode_state=driver.episode_state,
            check_cancelled=lambda: self._check_cancelled(),
            chunk_context=driver.prediction_scope,
        )
        return self._last_obs

    @tool(requires_action_model=True)
    def wam_act(
        self,
        prompt: Annotated[str, Field(min_length=1)] | None = None,
        *,
        max_chunks: Annotated[int, Field(strict=True, ge=1, le=4)] = 1,
    ) -> ToolResult:
        """Execute bounded WAM action chunks on current observations. Omit prompt for the native task, or supply a subtask for this call. Inspect the resulting state before continuing; predictions do not establish task success. Episode termination prevents the next chunk, not remaining actions within the current chunk.

        Args:
            prompt: Concrete instruction for this call; omit or null for the native task.
            max_chunks: One to four predictions before planner feedback (default 1).
        """
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError("prompt must be a non-empty instruction or null")
        if type(max_chunks) is not int or not 1 <= max_chunks <= 4:
            raise ValueError("max_chunks must be an integer between 1 and 4")
        return self._make_wam_provider()._dispatch(prompt=prompt, max_chunks=max_chunks)

    @tool(requires_action_model=True)
    def pi0_pick(
        self,
        prompt: str,
        *,
        max_chunks: int = 24,
        lift_thresh: float = 0.05,
        gripper_closed_thresh: float = 0.06,
        gripper_open_thresh: float = 0.0,
        descent_thresh: float = 0.1,
    ) -> ToolResult:
        """Pi0.5 closed-loop pick. Use it for the grasp; YOU then do every move_to and release. Use modest max_chunks and verify the grasp from EEF lift, gripper closure, and available images.

        Args:
            prompt: Pi0 prompt (e.g. 'pick up the akita black bowl').
            max_chunks: Action-chunk budget (default 24)
            lift_thresh: EEF post-descent ascent threshold for success, m (default 0.05)
            gripper_closed_thresh: Finger-separation closed threshold (default 0.06)
            gripper_open_thresh: Minimum finger separation accepted as a held object (default 0.0)
            descent_thresh: Required descent before lift detection, m (default 0.10)
        """
        return self._make_pi0_pick_provider()._dispatch(
            prompt=prompt,
            max_chunks=max_chunks,
            lift_thresh=lift_thresh,
            gripper_closed_thresh=gripper_closed_thresh,
            gripper_open_thresh=gripper_open_thresh,
            descent_thresh=descent_thresh,
        )

    @tool(requires_action_model=True)
    def pi0_doubled(self, prompt: str, *, max_chunks: int = 20) -> ToolResult:
        """Pi0.5 closed-loop contact skill for non-pick interactions (e.g. stove/knob/button/short push). Returned success/task_success only mirrors official termination; for intermediate contact skills, success=false does not necessarily mean the contact interaction failed. Inspect image/state evidence. Do not use it as a general pick/place shortcut.

        Args:
            prompt: Contact-skill prompt, e.g. 'turn on the stove'.
            max_chunks: Action-chunk budget (default 20)
        """
        return self._make_pi0_doubled_provider()._dispatch(
            prompt=prompt, max_chunks=max_chunks
        )

    def _read_position(self) -> np.ndarray:
        return self._last_obs_eef_pos

    def _episode_ended(self) -> bool:
        return self.env.terminated or self.env.truncated

    def _read_yaw_error(self, target_angle: float) -> float | None:
        quat = self.env.raw_obs()["robot0_eef_quat"]
        yaw = yaw_from_quat_wxyz(to_wxyz(quat, "xyzw"))
        return None if yaw is None else wrap_angle_rad(target_angle - yaw)

    def _step_towards(
        self,
        error: np.ndarray,
        yaw_error: float | None,
        *,
        step_clip: float,
        coarse_step_clip: float | None,
        action_scale: float,
        yaw_step_clip: float,
        gripper: float,
    ) -> None:
        action = np.zeros(7, dtype=np.float32)
        limit = _effective_step_clip(
            float(np.linalg.norm(error)), step_clip, coarse_step_clip
        )
        delta = np.clip(error, -limit, limit)
        action[:3] = np.clip(delta / action_scale, -1.0, 1.0)
        if yaw_error is not None:
            dyaw = np.clip(yaw_error, -yaw_step_clip, yaw_step_clip)
            action[5] = np.clip(dyaw / _MOVE_ROTATION_DIVISOR, -1.0, 1.0)
        action[6] = gripper
        self._step_env(action)

    @tool
    def move_to(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        *,
        max_steps: int = 80,
        gripper: float | Literal["hold"] = -1.0,
        step_clip: float = 0.025,
        tol: float = 0.012,
        action_scale: float = 0.05,
        target_yaw: float | None = None,
        yaw_step_clip: float = 0.1,
        yaw_tol: float = 0.02,
        coarse_step_clip: float | None = None,
    ) -> ToolResult:
        """Scripted EEF servo to a world-frame XYZ target via the OSC controller. Holds orientation unless target_yaw is supplied; then both position and yaw must converge. Use rotate_pitch or move_pose for pitch changes. gripper: -1 = open, +1 = close. NEVER command a single move_to with |Δxy| > 0.30 — OSC flips IK and the run corrupts; split long traversal into 2-3 mid waypoints at carry z.

        Args:
            xyz: World-frame target [x, y, z] in meters
            gripper: -1 opens, +1 closes, 0 or "hold" preserves preload (default -1)
            tol: Position tolerance, m (default 0.012)
            step_clip: Per-step Δxyz cap before action_scale, m (default 0.025)
            max_steps: Step budget (default 80)
            action_scale: OSC action scale (default 0.05)
            target_yaw: Optional world-frame yaw target in radians
            yaw_step_clip: Yaw error limit before 5x gain, in radians (default 0.10).
            yaw_tol: Positive finite yaw tolerance, rad (default 0.02)
            coarse_step_clip: Optional larger translation cap beyond 4.5 cm;
                interpolates to step_clip at 1.5 cm. Omit for a fixed cap.
        """
        target = _normalize_xyz(xyz)
        step_clip = positive_finite(step_clip, "step_clip")
        action_scale = positive_finite(action_scale, "action_scale")
        yaw_step_clip = positive_finite(yaw_step_clip, "yaw_step_clip")
        grip = _gripper_command(gripper)
        if coarse_step_clip is not None:
            coarse_step_clip = positive_finite(coarse_step_clip, "coarse_step_clip")

        if target_yaw is None:
            read_yaw_error = None
        else:
            target_angle = float(target_yaw)
            if not np.isfinite(target_angle):
                raise ValueError(f"target_yaw must be finite, got {target_yaw!r}")
            read_yaw_error = partial(self._read_yaw_error, target_angle)

        outcome = servo_move_to(
            target,
            read_position=self._read_position,
            step_towards=partial(
                self._step_towards,
                step_clip=step_clip,
                coarse_step_clip=coarse_step_clip,
                action_scale=action_scale,
                yaw_step_clip=yaw_step_clip,
                gripper=grip,
            ),
            max_steps=max_steps,
            pos_tol=tol,
            is_done=self._episode_ended,
            read_yaw_error=read_yaw_error,
            yaw_tol=yaw_tol,
        )
        if outcome.status == "degenerate_orientation":
            return ToolResult(
                data={
                    "error": (
                        "Cannot control yaw: EEF local X axis is nearly vertical "
                        "(horizontal projection < 1e-6). Reorient the EEF before retrying."
                    ),
                    "name": "move_to",
                    "reached": outcome.reached,
                    "move_status": outcome.status,
                }
            )

        data: dict[str, Any] = {
            "name": "move_to",
            "reached": outcome.reached,
            "move_status": outcome.status,
            "target_xyz": target,
            "final_eef_pos": [round(x, 4) for x in outcome.final_xyz],
            "final_dist_m": round(outcome.position_error_m, 4),
            "steps_used": outcome.steps_used,
            "max_steps": max_steps,
            "terminated": self.env.terminated,
            "truncated": self.env.truncated,
        }
        if outcome.yaw_error_rad is not None:
            data["final_yaw_error_rad"] = round(float(outcome.yaw_error_rad), 4)
        return ToolResult(data=data)

    @tool
    def rotate_wrist(
        self,
        *,
        target_yaw: float | None = None,
        delta_yaw: float | None = None,
        gripper: float = 1.0,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.1,
        pos_tol: float = 0.03,
    ) -> ToolResult:
        """Rotate the wrist around the world Z-axis. Provide either target_yaw (absolute) or delta_yaw (relative). Holds xyz fixed by servoing back to the entry pose; the result carries converged, position_hold_ok, and max_pos_drift_m.

        Args:
            target_yaw: Absolute world-frame yaw target, rad
            delta_yaw: Relative yaw delta, rad
            gripper: Gripper command held during rotation (default +1)
            max_steps: Step budget (default 40)
            tol: Yaw tolerance, rad (default 0.02)
            step_clip: Per-step yaw clip, rad (default 0.10)
            pos_tol: Position-hold tolerance on max xyz drift, m (default 0.03)
        """
        from scipy.spatial.transform import Rotation as _R

        # LIBERO OSC_POSE scaling: metres/radians per normalized action unit.
        action_scale = 0.05
        rot_scale = 0.5

        def _yaw_of(quat_xyzw):
            # robot0_eef_quat in libero+robosuite is xyzw (scipy convention).
            q = quat_xyzw
            rot = _R.from_quat([q[0], q[1], q[2], q[3]])
            R = rot.as_matrix()
            # World-frame yaw: angle of the eef x-axis projected onto the
            # world xy plane. Robust to gripper-down (R[2,2]≈-1) which is
            # where the euler 'zyx' chart flips sign.
            return float(np.arctan2(R[1, 0], R[0, 0]))

        raw = self.env.raw_obs()
        cur_quat = raw["robot0_eef_quat"]
        start_yaw = _yaw_of(cur_quat)
        if target_yaw is None and delta_yaw is None:
            return ToolResult(
                data={"error": "need target_yaw or delta_yaw", "name": "rotate_wrist"}
            )
        if target_yaw is None:
            target_yaw = start_yaw + float(delta_yaw)
        hold_xyz = np.array(self._last_obs_eef_pos, dtype=np.float32, copy=True)
        max_drift = 0.0

        def _record_drift() -> None:
            nonlocal max_drift
            drift = float(np.linalg.norm(self._last_obs_eef_pos - hold_xyz))
            if drift > max_drift:
                max_drift = drift

        traj = []
        for step in range(max_steps):
            _record_drift()
            raw = self.env.raw_obs()
            cur_yaw = _yaw_of(raw["robot0_eef_quat"])
            err = float(target_yaw - cur_yaw)
            # wrap to [-pi, pi]
            err = (err + np.pi) % (2 * np.pi) - np.pi
            traj.append({"step": step, "yaw": round(cur_yaw, 4), "err": round(err, 4)})
            if abs(err) < tol:
                break
            cur_xyz = self._last_obs_eef_pos
            step_dyaw = float(np.clip(err, -step_clip, step_clip))
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip((hold_xyz - cur_xyz) / action_scale, -1.0, 1.0)
            action[5] = float(np.clip(step_dyaw / rot_scale, -1.0, 1.0))
            action[6] = float(gripper)
            self._step_env(action)
            if self.env.terminated or self.env.truncated:
                break
        final_yaw = _yaw_of(self.env.raw_obs()["robot0_eef_quat"])
        final_err = float((target_yaw - final_yaw + np.pi) % (2 * np.pi) - np.pi)
        _record_drift()
        max_pos_drift_m = round(max_drift, 4)
        return ToolResult(
            data={
                "name": "rotate_wrist",
                "start_yaw": round(start_yaw, 4),
                "target_yaw": round(float(target_yaw), 4),
                "final_yaw": round(final_yaw, 4),
                "final_err": round(final_err, 4),
                "converged": abs(final_err) < tol,
                "max_pos_drift_m": max_pos_drift_m,
                "position_hold_ok": max_pos_drift_m <= pos_tol,
                "steps_used": len(traj),
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def rotate_pitch(
        self,
        *,
        target_pitch: float | None = None,
        delta_pitch: float | None = None,
        gripper: float = 1.0,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.1,
        pos_tol: float = 0.03,
    ) -> ToolResult:
        """Tilt the gripper around the world X-axis. Provide either target_pitch (absolute) or delta_pitch (relative). Holds xyz and yaw fixed by servoing back to the entry pose; the result carries converged, position_hold_ok, and max_pos_drift_m. Use before threading the gripper into a narrow opening whose front face normal is along world ±y (e.g. microwave cavity).

        Args:
            target_pitch: Absolute world-frame pitch target, rad
            delta_pitch: Relative pitch delta, rad
            gripper: Gripper command held during rotation (default +1)
            max_steps: Step budget (default 40)
            tol: Pitch tolerance, rad (default 0.02)
            step_clip: Per-step pitch clip, rad (default 0.10)
            pos_tol: Position-hold tolerance on max xyz drift, m (default 0.03)
        """
        from scipy.spatial.transform import Rotation as _R

        # LIBERO OSC_POSE scaling: metres/radians per normalized action unit.
        action_scale = 0.05
        rot_scale = 0.5

        def _pitch_of(quat_xyzw):
            q = quat_xyzw
            R = _R.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
            return float(np.arctan2(R[1, 2], -R[2, 2]))

        def _yaw_of(quat_xyzw):
            q = quat_xyzw
            R = _R.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
            return float(np.arctan2(R[1, 0], R[0, 0]))

        raw = self.env.raw_obs()
        start_quat = raw["robot0_eef_quat"]
        start_pitch = _pitch_of(start_quat)
        if target_pitch is None and delta_pitch is None:
            return ToolResult(
                data={
                    "error": "need target_pitch or delta_pitch",
                    "name": "rotate_pitch",
                }
            )
        if target_pitch is None:
            target_pitch = start_pitch + float(delta_pitch)
        start_yaw = _yaw_of(start_quat)
        hold_xyz = np.array(self._last_obs_eef_pos, dtype=np.float32, copy=True)
        max_drift = 0.0

        def _record_drift() -> None:
            nonlocal max_drift
            drift = float(np.linalg.norm(self._last_obs_eef_pos - hold_xyz))
            if drift > max_drift:
                max_drift = drift

        traj = []
        for step in range(max_steps):
            _record_drift()
            raw = self.env.raw_obs()
            cur_quat = raw["robot0_eef_quat"]
            cur_pitch = _pitch_of(cur_quat)
            err = float(target_pitch - cur_pitch)
            err = (err + np.pi) % (2 * np.pi) - np.pi
            traj.append(
                {"step": step, "pitch": round(cur_pitch, 4), "err": round(err, 4)}
            )
            if abs(err) < tol:
                break
            cur_xyz = self._last_obs_eef_pos
            cur_yaw = _yaw_of(cur_quat)
            yaw_err = float((start_yaw - cur_yaw + np.pi) % (2 * np.pi) - np.pi)
            step_dpitch = float(np.clip(err, -step_clip, step_clip))
            step_dyaw = float(np.clip(yaw_err, -step_clip, step_clip))
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip((hold_xyz - cur_xyz) / action_scale, -1.0, 1.0)
            action[3] = float(np.clip(step_dpitch / rot_scale, -1.0, 1.0))
            action[5] = float(np.clip(step_dyaw / rot_scale, -1.0, 1.0))
            action[6] = float(gripper)
            self._step_env(action)
            if self.env.terminated or self.env.truncated:
                break
        final_quat = self.env.raw_obs()["robot0_eef_quat"]
        final_pitch = _pitch_of(final_quat)
        final_err = float((target_pitch - final_pitch + np.pi) % (2 * np.pi) - np.pi)
        _record_drift()
        max_pos_drift_m = round(max_drift, 4)
        return ToolResult(
            data={
                "name": "rotate_pitch",
                "start_pitch": round(start_pitch, 4),
                "target_pitch": round(float(target_pitch), 4),
                "final_pitch": round(final_pitch, 4),
                "final_err": round(final_err, 4),
                "converged": abs(final_err) < tol,
                "max_pos_drift_m": max_pos_drift_m,
                "position_hold_ok": max_pos_drift_m <= pos_tol,
                "steps_used": len(traj),
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def move_pose(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None,
        *,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        gripper: float | Literal["hold"] = -1.0,
        step_clip: float = 0.02,
        pitch_step: float = 0.08,
        yaw_step: float = 0.08,
        tol: float = 0.012,
        ori_tol: float = 0.05,
        action_scale: float = 0.05,
        max_steps: int = 150,
        quaternion_xyzw: Annotated[list[float], Field(min_length=4, max_length=4)]
        | None = None,
        coarse_step_clip: float | None = None,
    ) -> ToolResult:
        """Servo position and orientation together, or rotate at the current position.

        Use joint motion for cabinet-front or low-shelf poses where moving and
        tilting separately can stall. Only requested orientation axes must converge.

        Args:
            xyz: World target [x, y, z] in meters; omit to rotate in place.
            target_pitch: Absolute native wrist pitch in radians, measured as
                atan2(R[1,2], -R[2,2]); this is not Euler Y.
            target_yaw: Absolute world-Z yaw in radians.
            gripper: -1 opens, +1 closes, 0 or "hold" preserves preload (default -1).
            step_clip: Per-axis translation cap in meters (default 0.02).
            pitch_step: Pitch error limit before 5x gain, in radians (default 0.08).
            yaw_step: Yaw error limit before 5x gain, in radians (default 0.08).
            tol: Position tolerance in meters (default 0.012).
            ori_tol: Orientation tolerance in radians (default 0.05).
            action_scale: OSC translation scale (default 0.05).
            max_steps: Non-negative action budget (default 150).
            quaternion_xyzw: Full orientation as a finite unit quaternion, with
                norm within 0.01 of one; mutually exclusive with pitch/yaw.
                The smaller of pitch_step and yaw_step limits the rotation
                error magnitude before gain.
            coarse_step_clip: Optional larger translation cap beyond 4.5 cm;
                interpolates to step_clip at 1.5 cm. Omit for a fixed cap.
        """
        from scipy.spatial.transform import Rotation

        if quaternion_xyzw is not None and (
            target_pitch is not None or target_yaw is not None
        ):
            raise ValueError("choose quaternion_xyzw or target_pitch/target_yaw")
        if xyz is None and all(
            value is None for value in (quaternion_xyzw, target_pitch, target_yaw)
        ):
            raise ValueError("move_pose requires xyz or an orientation target")
        for name, value in (("target_pitch", target_pitch), ("target_yaw", target_yaw)):
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        step_clip = positive_finite(step_clip, "step_clip")
        pitch_step = positive_finite(pitch_step, "pitch_step")
        yaw_step = positive_finite(yaw_step, "yaw_step")
        tol = positive_finite(tol, "tol")
        ori_tol = positive_finite(ori_tol, "ori_tol")
        action_scale = positive_finite(action_scale, "action_scale")
        if coarse_step_clip is not None:
            coarse_step_clip = positive_finite(coarse_step_clip, "coarse_step_clip")
        if isinstance(max_steps, bool) or int(max_steps) != max_steps or max_steps < 0:
            raise ValueError(f"max_steps must be non-negative, got {max_steps!r}")
        grip = _gripper_command(gripper)
        goal = None
        if quaternion_xyzw is not None:
            quat = np.asarray(quaternion_xyzw, dtype=np.float64)
            if (
                quat.shape != (4,)
                or not np.isfinite(quat).all()
                or abs(float(np.linalg.norm(quat)) - 1.0) > 0.01
            ):
                raise ValueError("quaternion_xyzw must be a finite unit quaternion")
            goal = Rotation.from_quat(quat)
        target = np.asarray(
            self.env.raw_obs()["robot0_eef_pos"]
            if xyz is None
            else _normalize_xyz(xyz),
            dtype=np.float64,
        ).copy()
        if not np.isfinite(target).all():
            raise ValueError(f"xyz must be finite, got {target.tolist()!r}")

        steps_used = 0
        while True:
            position = self._last_obs_eef_pos
            current = Rotation.from_quat(self.env.raw_obs()["robot0_eef_quat"])
            pitch, yaw = _native_pitch_yaw(current.as_matrix())
            error = target - position
            distance = float(np.linalg.norm(error))
            if goal is not None:
                rotation_error = (goal * current.inv()).as_rotvec()
                angle = float(np.linalg.norm(rotation_error))
                orientation_reached = angle < ori_tol
            else:
                pitch_error = (
                    0.0
                    if target_pitch is None
                    else wrap_angle_rad(target_pitch - pitch)
                )
                yaw_error = (
                    0.0 if target_yaw is None else wrap_angle_rad(target_yaw - yaw)
                )
                orientation_reached = (
                    abs(pitch_error) < ori_tol and abs(yaw_error) < ori_tol
                )
            if distance < tol and orientation_reached:
                status = "reached"
                break
            if self.env.terminated or self.env.truncated:
                status = "episode_ended"
                break
            if steps_used == max_steps:
                status = "not_reached"
                break
            limit = _effective_step_clip(distance, step_clip, coarse_step_clip)
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip(
                np.clip(error, -limit, limit) / action_scale, -1.0, 1.0
            )
            if goal is not None:
                rotation_step = min(pitch_step, yaw_step)
                increment = rotation_error
                if angle > rotation_step:
                    increment = rotation_error * (rotation_step / angle)
            else:
                increment = np.array(
                    [
                        np.clip(pitch_error, -pitch_step, pitch_step),
                        0.0,
                        np.clip(yaw_error, -yaw_step, yaw_step),
                    ]
                )
            action[3:6] = np.clip(increment / _MOVE_ROTATION_DIVISOR, -1.0, 1.0)
            action[6] = grip
            self._step_env(action)
            steps_used += 1

        data: dict[str, Any] = {
            "name": "move_pose",
            "reached": status == "reached",
            "move_status": status,
            "target_xyz": target.tolist(),
            "final_eef_pos": [round(float(x), 4) for x in position],
            "final_dist_m": round(distance, 4),
            "final_pitch": round(pitch, 4),
            "final_yaw": round(yaw, 4),
            "steps_used": steps_used,
            "max_steps": max_steps,
            "terminated": self.env.terminated,
            "truncated": self.env.truncated,
        }
        if goal is not None:
            data.update(
                target_quaternion_xyzw=goal.as_quat().tolist(),
                final_quaternion_xyzw=current.as_quat().tolist(),
                orientation_error_rad=angle,
            )
        else:
            if target_pitch is not None:
                data.update(
                    target_pitch=target_pitch, final_pitch_error_rad=pitch_error
                )
            if target_yaw is not None:
                data.update(target_yaw=target_yaw, final_yaw_error_rad=yaw_error)
        return ToolResult(data=data)

    @tool
    def move_delta(
        self,
        dxyz: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None,
        *,
        rotation_vector_world: Annotated[list[float], Field(min_length=3, max_length=3)]
        | None = None,
        delta_pitch: float | None = None,
        delta_yaw: float | None = None,
        pitch_step: float | None = None,
        yaw_step: float | None = None,
        ori_tol: float | None = None,
        gripper: float | Literal["hold"] = "hold",
        max_steps: Annotated[int, Field(gt=0, le=1000)] = 120,
        step_clip: float = 0.008,
        tol: float = 0.003,
        coarse_step_clip: float | None = None,
    ) -> ToolResult:
        """Move relative to the execution-start pose in world coordinates.

        Args:
            dxyz: World-axis displacement in meters, norm at most 0.30.
                Defaults to zero for rotation; pure translation must be nonzero.
            rotation_vector_world: World-axis rotation vector in radians;
                R_goal = Exp(vector) @ R_start. Mutually exclusive with pitch/yaw.
                The smaller of pitch_step and yaw_step limits the rotation
                error magnitude before gain.
            delta_pitch: Increment in native wrist pitch, radians.
            delta_yaw: Increment in world-Z yaw, radians.
            pitch_step: Pitch error limit before 5x gain, in radians (default 0.08).
            yaw_step: Yaw error limit before 5x gain, in radians (default 0.08).
            ori_tol: Rotation-only orientation tolerance, radians (default 0.05).
            gripper: -1 opens, +1 closes, 0 or "hold" preserves preload (default "hold").
            max_steps: Action budget from 1 to 1000 (default 120).
            step_clip: Per-axis translation cap, meters (default 0.008);
                at most 0.025 for pure translation.
            tol: Position tolerance, meters (default 0.003);
                at most 0.02 for pure translation.
            coarse_step_clip: Optional larger translation cap beyond 4.5 cm;
                interpolates to step_clip at 1.5 cm. Omit for a fixed cap.
        """
        delta = np.asarray([0.0, 0.0, 0.0] if dxyz is None else dxyz, dtype=np.float64)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("dxyz must contain three finite numbers")
        distance = float(np.linalg.norm(delta))
        if distance > 0.30:
            raise ValueError(f"dxyz norm must be at most 0.30 m, got {distance}")
        if rotation_vector_world is not None and (
            delta_pitch is not None or delta_yaw is not None
        ):
            raise ValueError("choose rotation_vector_world or delta_pitch/delta_yaw")
        has_rotation = any(
            value is not None
            for value in (rotation_vector_world, delta_pitch, delta_yaw)
        )
        # Preserve Lento's translation-only limits. Moves with rotation use
        # move_pose, which accepts any finite positive step_clip and tol.
        if not has_rotation:
            if any(value is not None for value in (pitch_step, yaw_step, ori_tol)):
                raise ValueError("rotation servo options require a rotation increment")
            if not (distance > 0 and 0 < step_clip <= 0.025 and 0 < tol <= 0.02):
                raise ValueError(
                    "pure translation requires nonzero dxyz, step_clip <= 0.025 and tol <= 0.02"
                )
        if (
            isinstance(max_steps, bool)
            or int(max_steps) != max_steps
            or not 1 <= max_steps <= 1000
        ):
            raise ValueError(
                f"max_steps must be an integer in [1, 1000], got {max_steps!r}"
            )
        grip = _gripper_command(gripper)
        if not -1.0 <= grip <= 1.0:
            raise ValueError(f"gripper must be in [-1, 1] or 'hold', got {gripper!r}")
        start = self.env.raw_obs()
        target = (
            np.asarray(start["robot0_eef_pos"], dtype=np.float64) + delta
        ).tolist()
        arguments = {
            "max_steps": max_steps,
            "gripper": grip,
            "step_clip": step_clip,
            "tol": tol,
            "coarse_step_clip": coarse_step_clip,
        }
        if has_rotation:
            from scipy.spatial.transform import Rotation

            orientation: dict[str, Any] = {}
            current = Rotation.from_quat(start["robot0_eef_quat"])
            if rotation_vector_world is not None:
                vector = np.asarray(rotation_vector_world, dtype=np.float64)
                if vector.shape != (3,) or not np.isfinite(vector).all():
                    raise ValueError(
                        "rotation_vector_world must contain three finite numbers"
                    )
                goal = Rotation.from_rotvec(vector) * current
                orientation["quaternion_xyzw"] = goal.as_quat().tolist()
            else:
                pitch, yaw = _native_pitch_yaw(current.as_matrix())
                if delta_pitch is not None:
                    orientation["target_pitch"] = pitch + delta_pitch
                if delta_yaw is not None:
                    orientation["target_yaw"] = yaw + delta_yaw
            result = self.move_pose(
                target,
                **orientation,
                **arguments,
                pitch_step=0.08 if pitch_step is None else pitch_step,
                yaw_step=0.08 if yaw_step is None else yaw_step,
                ori_tol=0.05 if ori_tol is None else ori_tol,
            )
        else:
            result = self.move_to(target, **arguments)
        result.data.update(
            name="move_delta", dxyz=delta.tolist(), coordinate_frame="world"
        )
        return result

    @tool
    def release(self, *, max_steps: int = 20) -> ToolResult:
        """Open the gripper for up to max_steps env steps while holding EEF in place. Triggers libero termination if the matching On/In predicate is met.

        Args:
            max_steps: Step budget (default 20)
        """
        assert max_steps > 0, f"max_steps must be > 0, got {max_steps}"
        start_grip = self._last_obs_gripper
        peak_grip = start_grip
        for step in range(max_steps):
            action = np.zeros(7, dtype=np.float32)
            action[6] = -1.0  # open
            self._step_env(action)
            peak_grip = max(peak_grip, self._last_obs_gripper)
            if self.env.terminated or self.env.truncated:
                break
        return ToolResult(
            data={
                "name": "release",
                "steps_used": step + 1,
                "start_gripper_opening": round(start_grip, 4),
                "peak_gripper_opening": round(peak_grip, 4),
                "final_gripper_opening": round(self._last_obs_gripper, 4),
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    @tool
    def set_gripper(self, *, gripper: float = -1.0, steps: int = 5) -> ToolResult:
        """Hold the current EEF pose and drive the gripper command for `steps` env steps. Use to firm up a grip mid-carry.

        Args:
            gripper: Gripper command: -1 open, +1 close (default -1)
            steps: Number of env steps (default 5)
        """
        g = float(gripper)
        n = int(steps)
        steps_used = 0
        for _ in range(n):
            if self.env.terminated or self.env.truncated:
                break
            action = np.zeros(7, dtype=np.float32)
            action[6] = g
            self._step_env(action)
            steps_used += 1
        return ToolResult(
            data={
                "name": "set_gripper",
                "gripper": g,
                "steps": n,
                "steps_used": steps_used,
                "terminated": self.env.terminated,
                "truncated": self.env.truncated,
            }
        )

    # ---- introspection helpers (for LLM-in-the-loop) ----

    @tool(readonly=True, exclude=("state",))
    def segment(
        self,
        prompt: str = "",
        camera: Literal["agentview", "wrist"] = "agentview",
        step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
        point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        min_score: float = 0.2,
        *,
        state: EnvState,
    ) -> ToolResult:
        """SAM3 visual segmentation over an existing run artifact. It never renders a new camera view. Provide exactly one text prompt or single positive point. A successful top-ranked mask is projected through the matching world map to produce world_xyz.

        Args:
            prompt: Object/text prompt to segment.
            camera: Artifact camera to use (default agentview).
            step: Step to segment; -1 = latest.
            point: Optional single positive point as [row, col]. Mutually exclusive with prompt.
            min_score: Minimum accepted mask score (default 0.2).
        """
        images: list[bytes] = []
        try:
            record = state.get(step)
        except Exception as exc:
            return ToolResult(data={"error": f"state step not available: {exc}"})
        nn = record.step_idx

        camera = camera or "agentview"
        prompt = prompt.strip()
        has_prompt = bool(prompt)
        has_point = point is not None
        if has_prompt == has_point:
            return ToolResult(
                data={"error": "segment needs exactly one of prompt or point"}
            )
        try:
            image_name, world_name, artifact_pairs = _select_segment_artifacts(
                state, record, camera
            )
        except ValueError as e:
            return ToolResult(data={"error": str(e)})
        if image_name is None or world_name is None:
            return ToolResult(
                data={
                    "error": "complete segment artifacts not found",
                    "step": nn,
                    "camera": camera,
                    "checked_artifacts": [
                        name
                        for (image, world) in artifact_pairs
                        for name in (image, world)
                        if name
                    ],
                }
            )

        try:
            data = self._sam3_client.segment(
                state.load_bytes(image_name, step=nn),
                text_prompt=prompt if has_prompt else None,
                point=point,
                min_score=min_score,
            )
        except ValueError as e:
            return ToolResult(
                data={
                    "error": str(e),
                    "step": nn,
                    "camera": camera,
                    "image_artifact": image_name,
                }
            )
        except Exception as e:
            return ToolResult(
                data={
                    "error": f"segmentation service call failed: {e}",
                    "step": nn,
                    "camera": camera,
                    "image_artifact": image_name,
                    "fallback": "Use manual visual localization and back_project.",
                }
            )

        # Reserve an index before writing; failed saves leave gaps, never reuse.
        with self._segment_index_lock:
            segment_index = self._segment_index
            self._segment_index += 1
        segment_name = f"segment_{segment_index:02d}.json"
        overlay_name = f"segment_overlay_{segment_index:02d}.png"
        saved_overlay = None
        mask = data.mask
        if data.found and isinstance(mask, np.ndarray):
            try:
                world_map = state.load(world_name, step=nn)
            except Exception as exc:
                world_result = {
                    "world_xyz": None,
                    "world_error": f"world map artifact not available: {exc}",
                    "expected_world_artifact": world_name,
                }
            else:
                world_result = _mask_to_world(mask, world_map)
                world_result["world_artifact"] = world_name
            overlay = _make_segment_overlay(state.load(image_name, step=nn), mask)
            if overlay is not None and state.save(
                overlay_name,
                overlay,
                step=nn,
            ):
                saved_overlay = overlay_name
        else:
            world_result = {
                "world_xyz": None,
                "world_error": data.reason or "segmentation did not find a mask",
            }

        segment_blob = {
            "found": data.found,
            "mode": "text" if has_prompt else "point",
            "camera": camera,
            "source_step": nn,
            "segment_index": segment_index,
            "image_artifact": image_name,
            "min_score": min_score,
            "score": round(float(data.score), 3) if data.score is not None else None,
            "box": data.box,
            "mask_shape": list(data.mask_shape) if data.mask_shape else None,
        }
        if has_prompt:
            segment_blob["prompt"] = prompt
        else:
            segment_blob["point"] = point
        if not data.found:
            segment_blob["error"] = data.reason or "SAM3 found no mask"
        segment_blob.update(world_result)
        saved_segment = state.save(
            segment_name,
            segment_blob,
            step=nn,
        )

        result = {
            "found": data.found,
            "step": nn,
            "camera": camera,
            "image_artifact": image_name,
            "score": segment_blob["score"],
            "box": segment_blob["box"],
            "world_xyz": segment_blob["world_xyz"],
            "world_error": segment_blob.get("world_error"),
        }
        if saved_segment is None:
            result["error"] = f"failed to persist segment artifact {segment_name}"
            result["code"] = "segment_artifact_save_failed"
            result["attempted_segment_artifact"] = segment_name
            if "error" in segment_blob:
                result["segmentation_error"] = segment_blob["error"]
            result["fallback"] = "Use manual visual localization and back_project."
        else:
            result["segment_artifact"] = saved_segment
        if saved_segment is not None and "error" in segment_blob:
            result["error"] = segment_blob["error"]
            result["fallback"] = "Use manual visual localization and back_project."
        if saved_overlay is not None:
            result["overlay_artifact"] = saved_overlay
            images.append(state.load_bytes(saved_overlay, step=nn))
        return ToolResult(data=result, images=images)


def _is_primitive_action(name: object) -> bool:
    """Whether ``name`` is a state-advancing LIBERO primitive.

    A primitive is any non-read-only tool on :class:`LiberoPrimitives`;
    read-only tools and non-strings read as ``False``.
    """
    if not isinstance(name, str):
        return False
    method = getattr(LiberoPrimitives, name, None)
    return isinstance(method, Tool) and not method.readonly


def write_recipe_from_states(
    state: EnvState, recipe_tag: str, *, output_dir: Path | str
) -> str:
    """Find a command sequence that gets ``terminated=True``.

    Export non-error LIBERO primitive commands and successful segment calls.
    """
    records = state.records()
    last_reset = max(
        (
            record.step_idx
            for record in records
            if (
                (record.command or {}).get("action") == "reset"
                and not (isinstance(record.result, dict) and record.result.get("error"))
            )
        ),
        default=-1,
    )
    command_events = []
    for record in records:
        if record.step_idx < last_reset:
            continue
        command = record.command
        result = record.result
        if (
            command is not None
            and command.get("action") != "segment"
            and _is_primitive_action(command.get("action"))
            and not (isinstance(result, dict) and result.get("error"))
        ):
            command_events.append(((record.step_idx, -1), command))

        for name in sorted(record.artifacts):
            # Older public calls used geometry_segment_<namespace>_<index>.
            # Internal geometry tags also contain the request index or part name.
            if not name.endswith(".json") or not (
                name.startswith("segment_")
                or re.fullmatch(r"geometry_segment_[^_]+_[0-9]+\.json", name)
            ):
                continue
            segment = state.load(name, step=record.step_idx)
            if name.startswith("geometry_segment_") and "image_shape" not in segment:
                continue
            if segment.get("error") or segment.get("found") is False:
                continue
            index = int(
                segment.get("segment_index", Path(name).stem.rsplit("_", 1)[-1])
            )
            segment_command = {"action": "segment", "camera": segment["camera"]}
            if segment.get("prompt"):
                segment_command["prompt"] = segment["prompt"]
            if segment.get("point") is not None:
                segment_command["point"] = segment["point"]
                if "image_shape" in segment:
                    segment_command["image_shape"] = segment["image_shape"]
            if segment.get("min_score", 0.2) != 0.2:
                segment_command["min_score"] = segment["min_score"]
            command_events.append(((record.step_idx, index), segment_command))

    # Never publish a failed trajectory as a recipe. The environment trace is
    # authoritative; an agent's self-reported finish status is not.
    solved = any(
        record.terminated for record in records if record.step_idx > last_reset
    )
    if not solved:
        return ""
    command_events.sort(key=lambda event: event[0])
    recipe_name = f"{recipe_tag}_recipe.jsonl"
    recipe_path = Path(output_dir) / recipe_name
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(
        "".join(json.dumps(command) + "\n" for _, command in command_events)
    )
    return recipe_name


def _metric_depth(depth: Any, camera_meta: dict) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    near = camera_meta.get("depth_near")
    far = camera_meta.get("depth_far")
    if near is not None and far is not None:
        d = near / (1.0 - d * (1.0 - near / far))
    return d


def _world_from_depth(depth_metric: np.ndarray, camera_meta: dict) -> np.ndarray:
    return world_from_depth(
        depth_metric,
        camera_meta["intrinsic_K"],
        camera_meta["extrinsic_cam2world"],
        camera_axes="opencv",
        mask_invalid=False,
    )


def dump_state(
    primitives: LiberoPrimitives,
    env_state: EnvState,
    log: dict | None = None,
) -> StepRecord:
    """Save one Libero observation through its owned state record."""
    raw = primitives.env.raw_obs()
    state = {
        "robot0_eef_pos": [float(x) for x in raw["robot0_eef_pos"]],
        "robot0_eef_quat": [float(x) for x in raw["robot0_eef_quat"]],
        "robot0_gripper_qpos": [float(x) for x in raw["robot0_gripper_qpos"]],
        "object_names": sorted(
            k[:-4]
            for k in raw
            if k.endswith("_pos") and "robot0" not in k and "to_robot" not in k
        ),
    }
    log = log or {}
    with env_state.record_step(
        state=state,
        terminated=primitives.env.terminated,
        truncated=primitives.env.truncated,
        command=log.get("command"),
        result=log.get("result"),
        elapsed_s=log.get("elapsed_s"),
        extras={
            "task_language": primitives.env.get_task_language(),
        },
    ) as step_idx:
        _save_observation_artifacts(primitives, env_state, step_idx, raw)
    return env_state.get(step_idx)


def _save_observation_artifacts(
    primitives: LiberoPrimitives,
    env_state: EnvState,
    step_idx: int,
    raw: dict[str, Any],
) -> None:
    env_state.save(
        "agentview_policy.png",
        primitives._last_obs["main_images"],
        step=step_idx,
    )

    # --- camera calibration (static for agentview): fetch metadata as needed ---
    agentview_meta = (
        primitives.env.get_camera_meta(
            camera_name="agentview",
            height=256,
            width=256,
        )
        or {}
    )
    if agentview_meta:
        cam_meta_out = dict(agentview_meta)
        cam_meta_out["projection"] = (
            "Select pixels on the calibrated agentview image. Use back_project "
            "for the same step and pixel grid to read their world coordinates."
        )
        cam_meta_out["note"] = (
            "The agentview_depth.npz observation is aligned with agentview.png. "
            "agentview_policy.png uses the Pi0 orientation and must not supply "
            "pixels for back-projection."
        )
        env_state.save(
            "agentview_metadata.json",
            cam_meta_out,
            step=step_idx,
        )

    # --- per-step RGB in the depth/K frame (vertical-flip of the raw buffer) ---
    # Agentview pixels align with the matching depth and calibration. The policy
    # image uses Pi0 orientation and must not supply back-projection pixels.
    try:
        ci = raw.get("agentview_image")
        if ci is not None:
            ci = np.asarray(ci)
            if ci.dtype != np.uint8:
                ci = ci.astype(np.uint8)
            env_state.save(
                "agentview.png",
                ci[::-1],
                step=step_idx,
            )
    except Exception as e:
        logger.warning("image_cam dump failed: %s", e)

    # --- per-step metric depth (agentview), native orientation, in meters ---
    try:
        d = raw.get("agentview_depth")
        if d is not None:
            # Vertical flip to align with the camera matrices: robosuite's
            # camera_utils projection M = K_exp @ inv(extrinsic) expects the
            # depth map in this frame. VERIFIED 5/5: projecting each GT object
            # world pos via M lands on a pixel whose depth_flip[row,col] matches
            # the object's surface depth (plate Δ6mm, cookies Δ14mm). So
            # Pixels in agentview.png align with agentview_depth.npz and the
            # per-step agentview metadata saved with the record artifacts.
            d = _metric_depth(d, agentview_meta)[::-1]
            env_state.save(
                "agentview_depth.npz",
                d.astype(np.float32),
                step=step_idx,
            )
            world = _world_from_depth(d, agentview_meta).astype(np.float32)
            env_state.save(
                "agentview_world.npz",
                world,
                step=step_idx,
            )
    except Exception as e:
        logger.warning("depth dump failed: %s", e)

    # --- per-step wrist camera (robot0_eye_in_hand), calibration frame ---
    try:
        wimg = raw.get("robot0_eye_in_hand_image")
        if wimg is None:
            logger.warning("wrist image missing from raw_obs")
        else:
            wimg = np.asarray(wimg)
            if wimg.dtype != np.uint8:
                wimg = wimg.astype(np.uint8)
            env_state.save(
                "wrist.png",
                wimg[::-1],
                step=step_idx,
            )
    except Exception as e:
        logger.warning("wrist image dump failed: %s", e)

    try:
        wdpt = raw.get("robot0_eye_in_hand_depth")
        if wdpt is None:
            logger.warning("wrist depth missing from raw_obs")
        else:
            wdpt_arr = np.asarray(wdpt, dtype=np.float32)
            height, width = wdpt_arr.shape[:2]
            wmeta = primitives.env.get_camera_meta(
                camera_name="robot0_eye_in_hand",
                height=int(height),
                width=int(width),
            )
            if wmeta is None:
                logger.warning("wrist camera meta missing; skipping wrist depth/world")
            else:
                wdpt_metric = _metric_depth(wdpt_arr, wmeta)[::-1]
                env_state.save(
                    "wrist_depth.npz",
                    wdpt_metric.astype(np.float32),
                    step=step_idx,
                )
                world_w = _world_from_depth(wdpt_metric, wmeta).astype(np.float32)
                env_state.save(
                    "wrist_world.npz",
                    world_w,
                    step=step_idx,
                )

                wmeta_out = dict(wmeta)
                wmeta_out["note"] = (
                    "MOVING camera: extrinsic_cam2world is for THIS step "
                    "only. The matching wrist world-map observation gives world "
                    "(x,y,z) for that pixel in the same world frame as the "
                    "agentview world-map artifact."
                )
                env_state.save(
                    "wrist_metadata.json",
                    wmeta_out,
                    step=step_idx,
                )
    except Exception as e:
        logger.warning("wrist depth/world dump failed: %s", e)

    try:
        rgb_hi, depth_hi = primitives.env.render_camera(
            camera_name="agentview",
            height=1024,
            width=1024,
            depth=True,
        )
        meta_hi = primitives.env.get_camera_meta("agentview", 1024, 1024)
        if meta_hi is None:
            raise RuntimeError("agentview camera metadata missing")
        env_state.save(
            "agentview_high.png",
            np.asarray(rgb_hi)[::-1],
            step=step_idx,
        )
        world_hi = _world_from_depth(
            _metric_depth(depth_hi, meta_hi)[::-1],
            meta_hi,
        ).astype(np.float16)
        env_state.save(
            "agentview_world_high.npz",
            world_hi,
            step=step_idx,
        )
    except Exception as e:
        logger.warning("agentview high-res dump failed: %s", e)

    try:
        rgb_wrist_hi, depth_wrist_hi = primitives.env.render_camera(
            camera_name="robot0_eye_in_hand",
            height=1024,
            width=1024,
            depth=True,
        )
        meta_wrist_hi = primitives.env.get_camera_meta("robot0_eye_in_hand", 1024, 1024)
        if meta_wrist_hi is None:
            raise RuntimeError("robot0_eye_in_hand camera metadata missing")
        env_state.save(
            "wrist_high.png",
            np.asarray(rgb_wrist_hi)[::-1],
            step=step_idx,
        )
        world_wrist_hi = _world_from_depth(
            _metric_depth(depth_wrist_hi, meta_wrist_hi)[::-1],
            meta_wrist_hi,
        ).astype(np.float16)
        env_state.save(
            "wrist_world_high.npz",
            world_wrist_hi,
            step=step_idx,
        )
    except Exception as e:
        logger.warning("wrist high-res dump failed: %s", e)


# ---------------------------------------------------------------------------
# Tool schema declarations (Anthropic-shaped canonical schema)
# ---------------------------------------------------------------------------


@tool(readonly=True, exclude=("state", "include_images"))
def view_env_state(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
    include_images: bool = True,
) -> ToolResult:
    """Read one recorded state and its observation artifacts. Step -1 selects the latest entry. Embeds policy, agentview, and wrist images when available. Use the calibration-frame images for pixel back-projection; JSON state alone is not enough. Use agentview for global tabletop layout and object locations; use wrist for close-range details near the gripper, occlusions, and container/cabinet interiors.

    Args:
        step: Step number; 0 = initial, -1 = latest.
    """
    images = []
    try:
        record = state.get(step)
    except Exception as exc:
        return ToolResult(data={"error": f"state step not available: {exc}"})

    nn = record.step_idx
    extras = record.extras
    out: dict = {
        "step": nn,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "state": record.state,
        "artifacts": sorted(record.artifacts),
    }
    out["task_language"] = extras.get("task_language")
    out["log"] = {
        "command": record.command,
        "result": record.result,
        "elapsed_s": record.elapsed_s,
    }
    if not include_images:
        return ToolResult(data=out)
    for camera, names in (
        ("agentview", ("agentview_policy.png",)),
        ("agentview", ("agentview_high.png", "agentview.png")),
        ("wrist", ("wrist_high.png", "wrist.png")),
    ):
        for name in names:
            if name not in record.artifacts:
                continue
            try:
                raw = state.load_bytes(name, step=nn)
            except FileNotFoundError:
                continue
            if name == "agentview_policy.png":
                world, role = None, "policy"
            else:
                suffix = "_high" if name.endswith("_high.png") else ""
                world = f"{camera}_world{suffix}.npz"
                role = "calibration_frame" if world in record.artifacts else "rgb_only"
            images.append(
                recorded_image(raw, record, camera, name, world=world, role=role)
            )
            break
    return ToolResult.from_images(out, images)


def _select_segment_artifacts(
    state: EnvState,
    record: StepRecord,
    camera: str,
) -> tuple[str | None, str | None, list[tuple[str | None, str | None]]]:
    if camera not in ("agentview", "wrist"):
        raise ValueError(f"unknown segment camera: {camera}")
    pairs = [
        (f"{camera}_high.png", f"{camera}_world_high.npz"),
        (f"{camera}.png", f"{camera}_world.npz"),
    ]
    for image_name, world_name in pairs:
        if (
            image_name in record.artifacts
            and world_name in record.artifacts
            and state.exists(image_name, step=record.step_idx)
            and state.exists(world_name, step=record.step_idx)
        ):
            return image_name, world_name, pairs
    return None, None, pairs


def _mask_to_world(
    mask: np.ndarray, world_map: np.ndarray, min_valid: int = 10
) -> dict:
    if world_map.ndim != 3 or world_map.shape[2] < 3:
        return {
            "world_xyz": None,
            "world_error": f"invalid world map shape: {tuple(world_map.shape)}",
            "n_pixels": int(mask.sum()),
            "n_valid": 0,
            "mask_resized_to_world_shape": False,
        }

    if mask.shape != world_map.shape[:2]:
        return {
            "world_xyz": None,
            "world_error": (
                f"mask/world shape mismatch: mask={tuple(mask.shape)}, "
                f"world={tuple(world_map.shape[:2])}"
            ),
            "n_pixels": int(mask.sum()),
            "n_valid": 0,
            "mask_resized_to_world_shape": False,
        }

    ys, xs = np.where(mask)
    if ys.size == 0:
        return {"world_xyz": None, "world_error": "empty mask"}

    pts = world_map[ys, xs].astype(np.float64)
    valid = np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 1e-6)
    pts = pts[valid]
    result = {
        "centroid_pixel": [
            int(round(float(np.median(xs)))),
            int(round(float(np.median(ys)))),
        ],
        "n_pixels": int(mask.sum()),
        "n_valid": int(pts.shape[0]),
        "mask_resized_to_world_shape": False,
    }
    if pts.shape[0] < min_valid:
        result.update(
            {
                "world_xyz": None,
                "world_error": f"too few valid depth pixels ({int(pts.shape[0])})",
            }
        )
        return result

    result["world_xyz"] = [
        round(float(np.median(pts[:, 0])), 4),
        round(float(np.median(pts[:, 1])), 4),
        round(float(np.median(pts[:, 2])), 4),
    ]
    return result


def _make_segment_overlay(
    image: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray | None:
    if image.ndim != 3 or image.shape[:2] != mask.shape:
        return None
    overlay = image.copy()
    red = np.zeros_like(overlay)
    red[..., 0] = 255
    overlay[mask] = (
        0.55 * overlay[mask].astype(np.float32) + 0.45 * red[mask].astype(np.float32)
    ).astype(np.uint8)
    return overlay


@tool(readonly=True, exclude=("state",))
def view_camera_meta(
    camera: Literal["agentview", "wrist"] = "agentview",
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read per-step camera calibration metadata from recorded artifacts.

    Args:
        camera: Camera metadata to read (default agentview).
        step: Metadata step to use; -1 = latest.
    """
    if camera not in ("agentview", "wrist"):
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use 'agentview' or 'wrist')"}
        )

    try:
        record = state.get(step)
        metadata_name = f"{camera}_metadata.json"
        if metadata_name not in record.artifacts:
            raise FileNotFoundError(metadata_name)
        meta = state.load(metadata_name, step=record.step_idx)
    except Exception as e:
        return ToolResult(data={"error": f"{camera} camera metadata not found: {e}"})

    if camera == "agentview":
        return ToolResult(data={"camera": "agentview", "camera_meta": meta})
    return ToolResult(
        data={"camera": "wrist", "step": record.step_idx, "camera_meta": meta}
    )


@tool(readonly=True, exclude=("state",))
def back_project(
    row: int | None = None,
    col: int | None = None,
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    camera: Literal["agentview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "high",
    row_range: list[int] | None = None,
    col_range: list[int] | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
    *,
    state: EnvState,
) -> ToolResult:
    """Back-project a pixel (row, col) to a world XYZ point using the selected camera's precomputed world map. Row 0 = top of image, col 0 = left. Returns world_xyz in meters.

    USE THIS to find where an object is in the world — look at the embedded high-resolution image returned by view_env_state to pick a pixel on the target object, then call back_project. The default resolution is high (1024x1024). Pass resolution='low' only for pixels from the embedded/standard 256 image. The pixel coordinates must come from the same camera and resolution requested here. Use camera='agentview' for global tabletop layout and object locations; use camera='wrist' for close-range details near the gripper, occlusions, and container/cabinet interiors. Sample several pixels on the object and median their xy for robustness.

    REGION MODE: pass row_range=[r0,r1] and col_range=[c0,c1] instead of row/col to get the midpoint of world xy over that pixel window, with an optional world-z band (z_min, z_max). Use it for the center of a container cavity or flat region, where a single-pixel or mask-median estimate is biased toward an edge/rim.

    Args:
        row: Pixel row (0=top) in the selected resolution image.
        col: Pixel column (0=left) in the selected resolution image.
        step: Depth/world-map step; 0 = initial, -1 = latest.
        camera: Camera to back-project from (default agentview).
        resolution: Coordinate system for row/col (default high). Use low only when row/col came from the embedded/standard 256 image.
        row_range: Region mode: [r0, r1] pixel row window. Requires col_range.
        col_range: Region mode: [c0, c1] pixel col window. Requires row_range.
        z_min: Region mode: keep only pixels with world z >= z_min.
        z_max: Region mode: keep only pixels with world z <= z_max.
    """
    if camera not in ("agentview", "wrist"):
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use 'agentview' or 'wrist')"}
        )
    if resolution not in ("high", "low"):
        return ToolResult(
            data={"error": f"bad resolution '{resolution}' (use 'high' or 'low')"}
        )

    region_mode = row_range is not None or col_range is not None
    if not region_mode and (row is None or col is None):
        return ToolResult(
            data={
                "error": (
                    "provide either (row, col) for a single pixel, or "
                    "row_range=[r0,r1] and col_range=[c0,c1] for a region center"
                )
            }
        )

    try:
        record = state.get(step)
    except Exception as e:
        return ToolResult(data={"error": f"state step not available: {e}"})
    nn = record.step_idx

    hi_artifact = f"{camera}_world_high.npz"
    low_artifact = f"{camera}_world.npz"
    source_artifact = hi_artifact if resolution == "high" else low_artifact
    if source_artifact not in record.artifacts:
        return ToolResult(
            data={
                "error": (
                    f"{camera} {resolution}-resolution world map not recorded for step {nn}"
                )
            }
        )

    try:
        world_map = state.load(source_artifact, step=nn)
        image = f"{camera}_high.png" if resolution == "high" else f"{camera}.png"
        validate_world_map(state, record, image, world_map)
    except ValueError as exc:
        return ToolResult(data={"error": str(exc)})
    except Exception as e:
        return ToolResult(
            data={
                "error": (
                    f"{camera} {resolution}-resolution artifact not found "
                    f"for step {nn}: {e}"
                )
            }
        )

    height, width = world_map.shape[:2]

    if region_mode:
        if row_range is None or col_range is None:
            return ToolResult(
                data={
                    "error": (
                        "region mode needs BOTH row_range=[r0,r1] and col_range=[c0,c1]"
                    )
                }
            )
        try:
            r0, r1 = int(row_range[0]), int(row_range[1])
            c0, c1 = int(col_range[0]), int(col_range[1])
        except Exception:
            return ToolResult(
                data={"error": "row_range/col_range must each be [min, max] integers"}
            )
        r0, r1 = sorted((max(0, r0), min(height, r1)))
        c0, c1 = sorted((max(0, c0), min(width, c1)))
        if r1 <= r0 or c1 <= c0:
            return ToolResult(
                data={
                    "error": (
                        f"empty region after clamping to image {height}x{width}: "
                        f"rows [{r0},{r1}] cols [{c0},{c1}]"
                    )
                }
            )
        window = (
            world_map[r0:r1, c0:c1].reshape(-1, world_map.shape[2]).astype(np.float64)
        )
        finite = np.isfinite(window).all(axis=1) & (
            np.abs(window[:, :3]).sum(axis=1) > 1e-6
        )
        pts = window[finite]
        n_total = int(pts.shape[0])
        if z_min is not None:
            pts = pts[pts[:, 2] >= float(z_min)]
        if z_max is not None:
            pts = pts[pts[:, 2] <= float(z_max)]
        if pts.shape[0] < 8:
            return ToolResult(
                data={
                    "error": (
                        f"too few valid pixels in region after z-filter "
                        f"({int(pts.shape[0])}); widen the window or the z band"
                    ),
                    "n_valid_before_zfilter": n_total,
                }
            )
        xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]
        center = [
            round(float((xs.min() + xs.max()) / 2.0), 4),
            round(float((ys.min() + ys.max()) / 2.0), 4),
            round(float(np.median(zs)), 4),
        ]
        return ToolResult(
            data={
                "camera": camera,
                "resolution": resolution,
                "mode": "region",
                "row_range": [r0, r1],
                "col_range": [c0, c1],
                "z_band": [z_min, z_max],
                "center_xyz": center,
                "median_xyz": [
                    round(float(np.median(xs)), 4),
                    round(float(np.median(ys)), 4),
                    round(float(np.median(zs)), 4),
                ],
                "n_valid": int(pts.shape[0]),
                "step": nn,
                "image_size": [height, width],
                "source_artifact": source_artifact,
            }
        )

    if row < 0 or row >= height or col < 0 or col >= width:
        return ToolResult(
            data={
                "error": (
                    f"pixel ({row},{col}) out of bounds; {camera} image is {height}x{width}"
                )
            }
        )

    depth_m = None
    if source_artifact == low_artifact:
        try:
            depth_artifact = f"{camera}_depth.npz"
            if depth_artifact not in record.artifacts:
                raise FileNotFoundError(depth_artifact)
            depth = state.load(depth_artifact, step=nn)
            if depth.ndim == 3:
                depth = depth[..., 0]
        except Exception as e:
            return ToolResult(
                data={"error": f"{camera} depth not found for step {nn}: {e}"}
            )
        depth_m = float(depth[row, col])
        if not np.isfinite(depth_m) or depth_m <= 0 or depth_m > 10:
            return ToolResult(
                data={
                    "error": (
                        f"invalid {camera} depth {depth_m:.3f}m at pixel "
                        f"({row},{col}); pick a different pixel"
                    )
                }
            )
    world_xyz_raw = world_map[row, col]
    if (
        not np.isfinite(world_xyz_raw).all()
        or float(np.abs(world_xyz_raw[:3]).sum()) <= 1e-6
    ):
        return ToolResult(
            data={"error": f"invalid {camera} world xyz at pixel ({row},{col})"}
        )
    world_xyz = [round(float(v), 4) for v in world_xyz_raw[:3]]

    out = {
        "camera": camera,
        "resolution": resolution,
        "pixel": [row, col],
        "world_xyz": world_xyz,
        "step": nn,
        "image_size": [height, width],
        "source_artifact": source_artifact,
    }
    if depth_m is not None:
        out["depth_m"] = round(depth_m, 4)
    return ToolResult(data=out)
