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

"""RLDX-1 action-model driver and providers for the RoboCasa agent.

Obs format mirrors robocasa's gym get_observation (state.* + video.{3 cams} +
annotation), stacked over the policy's video_delta_indices history, batch dim = 1,
with session-level ``request_reset()`` for the RLDX memory module.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import imageio.v2 as imageio
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from robots.robocasa.env_client import RoboCasaEnvClient
from rpent.session.env_capture import CapturingEnvClient
from rpent.tools.base import Tool, ToolResult
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ActionModelRunResult,
    resolve_predict_is_stateless,
    run_action_model,
    step_actions_with_cancel,
)
from rpent.tools.robot.capabilities import (
    ActionModelClient,
    ActionModelDriver,
    ChunkOutcome,
    EpisodeState,
)
from rpent.utils.logging import get_logger

logger = get_logger("rldx_skill")

DEFAULT_RLDX_MAX_CHUNKS = 70
DEFAULT_RLDX_N_ACTION_STEPS = 8
DEFAULT_RLDX_SETTLE_EPS = 0.012
DEFAULT_RLDX_MAX_CHUNKS_CAP = 200

RLDX_SKILL_DESCRIPTION = (
    "RLDX VLA closed-loop skill — FULL base motion allowed. The VLA drives both "
    "arm and mobile base. Use for full-body tasks where the base must reposition "
    "(e.g. navigating to a counter while reaching). Pass the complete live "
    "task_language verbatim; the runtime always uses that environment language "
    "for RLDX. Do NOT interrupt consecutive VLA calls with manual primitives — "
    "that breaks VLA frame history continuity (sets vla_desync=True)."
)

RLDX_ARM_DESCRIPTION = (
    "RLDX VLA closed-loop skill — base CLAMPED to small motions (base_clip=0.1 "
    "default). The VLA drives the arm for precise micro-alignment (e.g. "
    "fine-tuning a grasp approach) but cannot drive the base away. Pass the "
    "complete live task_language verbatim; the runtime always uses that "
    "environment language for RLDX. Do NOT interrupt consecutive VLA calls with "
    "manual primitives."
)


def _default_settle_patience() -> int:
    return int(os.environ.get("RLDX_SETTLE_PATIENCE", 999))


class _RldxExtraArgsBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(
        description="Complete live task_language, copied verbatim",
    )
    force_reset: bool = Field(
        default=False,
        description="Force VLA frame history reset (default False)",
    )
    n_action_steps: int = Field(
        default=DEFAULT_RLDX_N_ACTION_STEPS,
        description="Actions per VLA chunk (default 8)",
    )
    settle_patience: int = Field(
        default_factory=_default_settle_patience,
        description=(
            "Settle step budget before declaring done (default 999; do NOT set small)"
        ),
    )
    settle_eps: float = Field(
        default=DEFAULT_RLDX_SETTLE_EPS,
        description="Settle position tolerance, m (default 0.012)",
    )


class RldxSkillExtraArgs(_RldxExtraArgsBase):
    """Extra tool arguments for full-body ``rldx_skill``."""

    base_clip: float | None = Field(
        default=None,
        description="Base motion magnitude cap (default null = no clamp)",
    )


class RldxArmExtraArgs(_RldxExtraArgsBase):
    """Extra tool arguments for base-clamped ``rldx_arm``."""

    base_clip: float | None = Field(
        default=0.1,
        description="Base motion magnitude cap (default 0.1 = small)",
    )


def _noop_cancel() -> None:
    """Default no-op cancellation hook."""


def resolve_rldx_call(
    env: Any,
    *,
    max_chunks: int,
    n_action_steps: int,
    settle_patience: int,
    prompt: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Apply formal env overrides and validate live task language and budgets.

    Returns ``(resolved_params, error_payload)``; exactly one is non-``None``.
    """
    configured_max_chunks = os.environ.get("RLDX_MAX_CHUNKS")
    if configured_max_chunks is not None:
        max_chunks = int(configured_max_chunks)
    configured_action_steps = os.environ.get("RLDX_ACTION_STEPS_PER_CHUNK")
    if configured_action_steps is not None:
        n_action_steps = int(configured_action_steps)
    configured_settle_patience = os.environ.get("RLDX_SETTLE_PATIENCE")
    if configured_settle_patience is not None:
        settle_patience = int(configured_settle_patience)
    for name, value in (
        ("max_chunks", max_chunks),
        ("n_action_steps", n_action_steps),
        ("settle_patience", settle_patience),
    ):
        if value < 1:
            return None, {"error": f"{name} must be positive; VLA was not executed"}
    task_lang = env.current_raw_obs.get("language") or env.get_task_language()
    if not task_lang:
        return None, {
            "error": "RoboCasa task language is unavailable; VLA was not executed",
            "effective_prompt": "",
            "prompt_overridden": False,
        }
    return (
        {
            "task_lang": task_lang,
            "max_chunks": max_chunks,
            "n_action_steps": n_action_steps,
            "settle_patience": settle_patience,
            "prompt_overridden": prompt != task_lang,
            "requested_prompt": prompt,
        },
        None,
    )


def attach_rldx_metadata(
    result: dict[str, Any], resolved: Mapping[str, Any]
) -> dict[str, Any]:
    """Attach effective RLDX runtime settings and prompt-override audit fields."""
    result["effective_prompt"] = resolved["task_lang"]
    result["effective_max_chunks"] = resolved["max_chunks"]
    result["effective_n_action_steps"] = resolved["n_action_steps"]
    result["effective_settle_patience"] = resolved["settle_patience"]
    result["prompt_overridden"] = resolved["prompt_overridden"]
    if resolved["prompt_overridden"]:
        result["requested_prompt"] = resolved["requested_prompt"]
    return result


@dataclass
class _ActiveRun:
    prompt: str
    base_clip: float | None
    n_action_steps: int
    settle_eps: float
    settle_patience: int
    pending_reset: bool
    base0: np.ndarray
    eef_prev: np.ndarray
    grip_prev: float
    eef_min_z: float
    recording: bool = False
    record_frame: Callable[[], Any] | None = None
    peak_lift: float = 0.0
    applied: int = 0
    settled: int = 0
    grasp_ever: bool = False
    grasp_obj: str | None = None
    last_cmd_close: bool = False
    pending_cmd_closes: list[bool] = field(default_factory=list)
    reset_completed: bool = False


class RoboCasaActionModelDriver:
    """RoboCasa :class:`ActionModelDriver` backing ``rldx_skill`` and ``rldx_arm``."""

    # RoboCasa365 evaluation renders the three VLA cameras at 256 instead of
    # create_env's 128 default. Evaluation observations and primitive output
    # are byte-identical at this resolution.
    VLA_OBS_RES = 256

    def __init__(
        self,
        env_client: RoboCasaEnvClient | CapturingEnvClient,
        vla_client: Any = None,
        check_cancelled: Callable[[], None] | None = None,
    ) -> None:
        self.env = env_client
        self._vla_client = vla_client
        self._check_cancelled = check_cancelled
        self._vdi: np.ndarray | None = None
        self._hist: deque[dict[str, Any]] | None = None
        self._unmap: Callable[[dict[str, np.ndarray]], Any] | None = None
        self._last_prompt: str | None = None
        self._last_success: bool | None = None
        self._run: _ActiveRun | None = None
        self._video_dir = os.environ.get("RLDX_VIDEO_DIR") or None
        self._video_fps = int(os.environ.get("RLDX_VIDEO_FPS", "20"))
        self._video_idx = 0
        self._frames: list[np.ndarray] | None = None

    @property
    def has_active_run(self) -> bool:
        """Return whether an RLDX rollout context is currently active."""
        return self._run is not None

    def _cancel_hook(self) -> Callable[[], None]:
        return (
            self._check_cancelled if self._check_cancelled is not None else _noop_cancel
        )

    def _load(self) -> None:
        if self._vdi is not None:
            return
        mod = self._vla_client.get_modality_config()
        self._vdi = np.asarray(mod["video_delta_indices"])
        self._hist = deque(maxlen=mod["hist_maxlen"])
        print(
            f"[rldx_skill] modality loaded via RPC; video_delta_indices={self._vdi.tolist()} "
            f"hist_maxlen={self._hist.maxlen}",
            flush=True,
        )

    # ---- obs construction (mirror robocasa gym get_observation) ----
    def _raw_frame(self, task_text: str) -> dict[str, Any]:
        e = self.env
        o = e.current_raw_obs
        r = self.VLA_OBS_RES
        vL = e.render_camera("robot0_agentview_left", height=r, width=r)
        vR = e.render_camera("robot0_agentview_right", height=r, width=r)
        vW = e.render_camera("robot0_eye_in_hand", height=r, width=r)
        return {
            "state.gripper_qpos": np.asarray(o["robot0_gripper_qpos"], np.float32),
            "state.base_position": np.asarray(o["robot0_base_pos"], np.float32),
            "state.base_rotation": np.asarray(o["robot0_base_quat"], np.float32),
            "state.end_effector_position_relative": np.asarray(
                o["robot0_base_to_eef_pos"], np.float32
            ),
            "state.end_effector_rotation_relative": np.asarray(
                o["robot0_base_to_eef_quat"], np.float32
            ),
            "video.robot0_agentview_left": vL.astype(np.uint8),
            "video.robot0_agentview_right": vR.astype(np.uint8),
            "video.robot0_eye_in_hand": vW.astype(np.uint8),
            "annotation.human.task_description": task_text,
        }

    def _seed_hist(self, task_text: str) -> None:
        """Pad the per-sim-step history with copies of the current frame."""
        assert self._hist is not None
        frame = self._raw_frame(task_text)
        self._hist.clear()
        maxlen = self._hist.maxlen or 1
        for _ in range(maxlen):
            self._hist.append(frame)

    def _record_frame(self, task_text: str) -> None:
        """Append one frame for the just-executed sim step."""
        assert self._hist is not None
        self._hist.append(self._raw_frame(task_text))

    def _capture_video_frame(self) -> None:
        """Collect side-by-side VLA camera frames already rendered into ``_hist``."""
        if self._frames is None or not self._hist:
            return
        f = self._hist[-1]
        try:
            tiles = [
                f["video.robot0_agentview_left"],
                f["video.robot0_agentview_right"],
                f["video.robot0_eye_in_hand"],
            ]
            self._frames.append(np.concatenate(tiles, axis=1))
        except Exception:
            pass

    def _flush_video(self) -> str | None:
        """Write the collected frames of the current rollout to ``cmd_NN.mp4``."""
        if self._video_dir is None or not self._frames:
            self._frames = None
            return None
        os.makedirs(self._video_dir, exist_ok=True)
        path = os.path.join(self._video_dir, f"cmd_{self._video_idx:02d}.mp4")
        try:
            imageio.mimwrite(
                path,
                self._frames,
                fps=self._video_fps,
                codec="libx264",
                macro_block_size=1,
            )
            print(
                f"[rldx_skill] wrote video ({len(self._frames)} frames) -> {path}",
                flush=True,
            )
        except Exception as exc:
            print(f"[rldx_skill] video write failed: {exc}", flush=True)
            path = None
        self._frames = None
        return path

    def _build_obs(self, task_text: str) -> dict[str, Any]:
        """Build the batched (n_envs=1), history-stacked observation dict."""
        assert self._hist is not None and self._vdi is not None
        buf = list(self._hist)
        idx = [len(buf) + (int(d) - 1) for d in self._vdi]
        idx = [max(0, min(len(buf) - 1, k)) for k in idx]
        cur = buf[-1]
        obs: dict[str, Any] = {}
        for k, v in cur.items():
            if k.startswith("video."):
                stack = np.stack([buf[j][k] for j in idx], axis=0)
                obs[k] = stack[None]
            elif k.startswith("state."):
                obs[k] = np.asarray(v)[None][None]
            else:
                obs[k] = [task_text]
        return obs

    def _build_env_action(
        self,
        eef_pos: Any,
        eef_rot: Any,
        gripper_close: Any,
        base_motion: Any,
        control_mode: Any,
    ) -> Any:
        """Assemble the native robosuite action via RoboCasa's eval key converter."""
        if self._unmap is None:
            from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter

            self._unmap = PandaOmronKeyConverter.unmap_action
        ad = self._unmap(
            {
                "action.end_effector_position": np.asarray(eef_pos, np.float64).reshape(
                    -1
                ),
                "action.end_effector_rotation": np.asarray(eef_rot, np.float64).reshape(
                    -1
                ),
                "action.gripper_close": np.asarray(gripper_close, np.float64).reshape(
                    -1
                ),
                "action.base_motion": np.asarray(base_motion, np.float64).reshape(-1),
                "action.control_mode": np.asarray(control_mode, np.float64).reshape(-1),
            }
        )
        return self.env.reassemble_env_action(ad)

    def _grasp_contact(self) -> tuple[bool, str | None]:
        """Direction-agnostic fingerpad-to-object contact check."""
        return self.env.grasp_contact()

    # ---- rollout lifecycle ----
    def begin_run(
        self,
        *,
        prompt: str,
        base_clip: float | None = None,
        force_reset: bool = False,
        n_action_steps: int = DEFAULT_RLDX_N_ACTION_STEPS,
        settle_patience: int = 2,
        settle_eps: float = DEFAULT_RLDX_SETTLE_EPS,
        recording: bool = False,
        record_frame: Callable[[], Any] | None = None,
    ) -> None:
        """Initialize per-rollout tracking state before chunk 0."""
        self._load()
        self._frames = [] if self._video_dir is not None else None
        new_task = bool(force_reset) or prompt != self._last_prompt
        self._last_prompt = prompt
        if new_task or not self._hist:
            self._seed_hist(prompt)
        self._last_success = False
        eef = np.asarray(self.env.eef_pos, np.float64).copy()
        self._run = _ActiveRun(
            prompt=prompt,
            base_clip=base_clip,
            n_action_steps=n_action_steps,
            settle_eps=settle_eps,
            settle_patience=settle_patience,
            pending_reset=new_task,
            base0=np.asarray(self.env.current_raw_obs["robot0_base_pos"], np.float64)[
                :2
            ].copy(),
            eef_prev=eef,
            grip_prev=float(self.env.gripper_qpos[0]),
            eef_min_z=float(eef[2]),
            recording=recording,
            record_frame=record_frame,
        )

    def should_restore_reset(self) -> bool:
        """Return whether a failed run has not yet applied its pending reset or stepped."""
        run = self._run
        return run is None or (run.applied == 0 and not run.reset_completed)

    def clear_run(self) -> None:
        """Clear any active rollout state and discard an unflushed video buffer."""
        self._run = None
        self._frames = None

    # ---- ActionModelDriver interface ----
    def get_policy_observation(self) -> dict[str, Any]:
        """Return the history-stacked policy observation for the current chunk."""
        prompt = self._run.prompt if self._run is not None else self._last_prompt or ""
        if self._hist is None:
            self._load()
        if not self._hist:
            self._seed_hist(prompt)
        return self._build_obs(prompt)

    def episode_state(self) -> EpisodeState:
        """Return termination state without polling ``check_success`` per step."""
        if self._run is not None:
            return EpisodeState(terminated=bool(self._last_success), truncated=False)
        success = bool(self.env.check_success())
        self._last_success = success
        return EpisodeState(terminated=success, truncated=False)

    def prediction_scope(self, model_input: Any) -> AbstractContextManager[Any]:
        """Scope one live prediction/execution chunk and request reset if pending."""
        del model_input
        prompt = self._run.prompt if self._run is not None else self._last_prompt or ""
        return self._prediction_scope_cm(prompt)

    @contextmanager
    def _prediction_scope_cm(self, prompt: str) -> Iterator[None]:
        run = self._run
        sent_reset = False
        if run is not None and run.pending_reset:
            run.pending_reset = False
            sent_reset = True
            request_reset = getattr(self._vla_client, "request_reset", None)
            if callable(request_reset):
                request_reset()
        ctx: AbstractContextManager[Any] = (
            self.env.prediction(prompt)
            if isinstance(self.env, CapturingEnvClient)
            else nullcontext()
        )
        try:
            with ctx:
                yield
        except BaseException:
            if sent_reset and run is not None and run.applied == 0:
                run.pending_reset = True
            raise
        else:
            if sent_reset and run is not None:
                run.reset_completed = True

    def decode_actions(self, prediction: dict[str, Any]) -> list[Any]:
        """Convert an RLDX dict prediction into clamped native RoboCasa actions."""
        run = self._run
        horizon = prediction["action.gripper_close"].shape[1]
        limit = min(run.n_action_steps, horizon) if run is not None else horizon
        base_clip = run.base_clip if run is not None else None
        eef_pos_all = np.asarray(prediction["action.end_effector_position"])[0]
        eef_rot_all = np.asarray(prediction["action.end_effector_rotation"])[0]
        grip_all = np.asarray(prediction["action.gripper_close"])[0]
        base_all = np.asarray(prediction["action.base_motion"])[0]
        mode_all = np.asarray(prediction["action.control_mode"])[0]

        actions: list[Any] = []
        cmd_closes: list[bool] = []
        for step in range(limit):
            base_motion = base_all[step]
            if base_clip is not None:
                base_motion = np.clip(base_motion, -base_clip, base_clip)
            cmd_closes.append(float(np.asarray(grip_all[step]).reshape(-1)[0]) >= 0.5)
            actions.append(
                self._build_env_action(
                    eef_pos_all[step],
                    eef_rot_all[step],
                    grip_all[step],
                    base_motion,
                    mode_all[step],
                )
            )
        if run is not None:
            run.pending_cmd_closes = cmd_closes
        return actions

    def execute_action_chunk(self, actions: Sequence[Any] | np.ndarray) -> ChunkOutcome:
        """Step decoded actions, update frame history, and evaluate chunk stop signals."""
        run = self._run
        step_idx = 0

        def _step_one(action: Any) -> None:
            nonlocal step_idx
            if run is not None and step_idx < len(run.pending_cmd_closes):
                run.last_cmd_close = run.pending_cmd_closes[step_idx]
            step_idx += 1
            self.env.step(action)
            if run is not None:
                if run.recording and run.record_frame is not None:
                    run.record_frame()
                run.applied += 1
                self._record_frame(run.prompt)
                self._capture_video_frame()
            elif self._hist is not None:
                self._record_frame(self._last_prompt or "")

        outcome = step_actions_with_cancel(
            actions,
            _step_one,
            check_cancelled=self._cancel_hook(),
            episode_state=self.episode_state,
        )

        if run is None:
            success = bool(self.env.check_success())
            self._last_success = success
            return ChunkOutcome(
                steps_executed=outcome.steps_executed,
                terminated=success,
                truncated=outcome.truncated,
                stopped=outcome.stopped,
                stop_detail=outcome.stop_detail,
            )

        g_now, g_obj = self._grasp_contact()
        if g_now:
            run.grasp_ever = True
            run.grasp_obj = run.grasp_obj or g_obj

        success = bool(self.env.check_success())
        self._last_success = success
        if success:
            return ChunkOutcome(
                steps_executed=outcome.steps_executed,
                terminated=True,
                truncated=False,
            )

        eef_now = np.asarray(self.env.eef_pos, np.float64)
        grip_now = float(self.env.gripper_qpos[0])
        run.eef_min_z = min(run.eef_min_z, float(eef_now[2]))
        run.peak_lift = max(run.peak_lift, float(eef_now[2] - run.eef_min_z))
        if (
            float(np.linalg.norm(eef_now - run.eef_prev)) < run.settle_eps
            and abs(grip_now - run.grip_prev) < 0.003
        ):
            run.settled += 1
            if run.settled >= run.settle_patience:
                return ChunkOutcome(
                    steps_executed=outcome.steps_executed,
                    terminated=False,
                    truncated=False,
                    stopped=True,
                    stop_detail="settled",
                )
        else:
            run.settled = 0
        run.eef_prev = eef_now.copy()
        run.grip_prev = grip_now
        return ChunkOutcome(
            steps_executed=outcome.steps_executed,
            terminated=False,
            truncated=False,
        )

    def format_result(self, run_result: ActionModelRunResult) -> dict[str, Any]:
        """Format an :class:`ActionModelRunResult` into the RoboCasa RLDX payload."""
        run = self._run
        if run is None:
            raise RuntimeError("format_result called with no active RLDX run")
        if run_result.terminated:
            status = "success"
        elif (
            run_result.stop_reason == "stopped" and run_result.stop_detail == "settled"
        ):
            status = "settled"
        else:
            status = "cap"

        grip = float(self.env.gripper_qpos[0])
        base1 = np.asarray(self.env.current_raw_obs["robot0_base_pos"], np.float64)[:2]
        grasp_now, gobj_now = self._grasp_contact()
        grasp_obj = gobj_now or run.grasp_obj
        held_apart = bool(run.last_cmd_close and 0.004 < grip < 0.039)
        grasped_now = bool(grasp_now or held_apart)
        grasp_detected = bool(run.grasp_ever or grasped_now)
        video_path = self._flush_video()
        self._video_idx += 1
        result: dict[str, Any] = {
            "ok": True,
            "prompt": run.prompt,
            "status": status,
            "chunks": run_result.chunks_executed,
            "steps_applied": run_result.steps_executed,
            "grasped": grasped_now,
            "grasp_detected": grasp_detected,
            "grasp_contact": bool(grasp_now),
            "held_apart": held_apart,
            "grasp_obj": grasp_obj,
            "gripper_qpos": round(grip, 3),
            "peak_lift": round(run.peak_lift, 3),
            "base_clip": run.base_clip,
            "base_drift": round(float(np.linalg.norm(base1 - run.base0)), 3),
        }
        if video_path:
            result["video"] = video_path
        return result

    # ---- direct driver rollout entry point ----
    def run(
        self,
        prompt: str,
        max_chunks: int = 15,
        n_action_steps: int = DEFAULT_RLDX_N_ACTION_STEPS,
        base_clip: float | None = None,
        settle_eps: float = DEFAULT_RLDX_SETTLE_EPS,
        settle_patience: int = 2,
        force_reset: bool = False,
        recording: bool = False,
        record_frame: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Drive RLDX-1 closed-loop through :func:`run_action_model`."""
        prev_last_prompt = self._last_prompt
        self.begin_run(
            prompt=prompt,
            base_clip=base_clip,
            force_reset=force_reset,
            n_action_steps=n_action_steps,
            settle_patience=settle_patience,
            settle_eps=settle_eps,
            recording=recording,
            record_frame=record_frame,
        )
        try:
            run_result = run_action_model(
                prepare_input=self.get_policy_observation,
                predict=self._vla_client.predict,
                execute_actions=self.execute_action_chunk,
                max_chunks=max_chunks,
                decode_actions=self.decode_actions,
                episode_state=self.episode_state,
                check_cancelled=self._cancel_hook(),
                chunk_context=self.prediction_scope,
                predict_is_stateless=resolve_predict_is_stateless(self._vla_client),
            )
            return self.format_result(run_result)
        except BaseException:
            if self.should_restore_reset():
                self._last_prompt = prev_last_prompt
            raise
        finally:
            self.clear_run()

    def reset_session(self) -> None:
        """Reset remote VLA session state and invalidate local frame history."""
        if self._vla_client is not None:
            try:
                self._vla_client.reset_session()
            except Exception:
                logger.warning(
                    "VLA reset_session RPC failed; RLDX memory/RTC state may "
                    "not be reset for the next task",
                    exc_info=True,
                )
        self._last_prompt = None
        self._last_success = None
        self.clear_run()
        if self._hist is not None:
            self._hist.clear()


class _RoboCasaRldxToolProvider(BaseToolProvider):
    """Wrap :class:`ActionModelProvider` with RoboCasa task-language and desync guards."""

    def __init__(
        self,
        *,
        provider: ActionModelProvider,
        driver: RoboCasaActionModelDriver,
        default_base_clip: float | None,
        get_primitives: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(provider.name)
        self._provider = provider
        self._driver = driver
        self._default_base_clip = default_base_clip
        self._get_primitives = get_primitives

    def tools(self) -> tuple[Tool, ...]:
        return tuple(
            tool.with_handler(partial(self._dispatch_guarded, tool))
            for tool in self._provider.tools()
        )

    def _dispatch_guarded(self, inner_tool: Tool, **kwargs: Any) -> ToolResult:
        raw_max_chunks = kwargs.get("max_chunks")
        if raw_max_chunks is None:
            raw_max_chunks = DEFAULT_RLDX_MAX_CHUNKS
        raw_n_action_steps = kwargs.get("n_action_steps", DEFAULT_RLDX_N_ACTION_STEPS)
        raw_settle_patience = kwargs.get("settle_patience", _default_settle_patience())
        resolved, error = resolve_rldx_call(
            self._driver.env,
            max_chunks=raw_max_chunks,
            n_action_steps=raw_n_action_steps,
            settle_patience=raw_settle_patience,
            prompt=kwargs.get("prompt"),
        )
        if error is not None:
            return ToolResult(data=error)
        assert resolved is not None

        primitives = (
            self._get_primitives() if self._get_primitives is not None else None
        )
        prev_desync = bool(getattr(primitives, "_vla_desync", False))
        prev_last_prompt = self._driver._last_prompt
        fr = bool(kwargs.get("force_reset", False)) or prev_desync
        recording = bool(getattr(primitives, "_recording", False))
        record_frame = getattr(primitives, "record_frame", None)
        base_clip = kwargs.get("base_clip", self._default_base_clip)
        settle_eps = kwargs.get("settle_eps", DEFAULT_RLDX_SETTLE_EPS)

        run_started = False
        try:
            self._driver.begin_run(
                prompt=resolved["task_lang"],
                base_clip=base_clip,
                force_reset=fr,
                n_action_steps=resolved["n_action_steps"],
                settle_patience=resolved["settle_patience"],
                settle_eps=settle_eps,
                recording=recording,
                record_frame=record_frame,
            )
            run_started = True
            if primitives is not None and hasattr(primitives, "_vla_desync"):
                primitives._vla_desync = False
            out = inner_tool.handler(
                prompt=resolved["task_lang"],
                base_clip=base_clip,
                max_chunks=resolved["max_chunks"],
                force_reset=fr,
                n_action_steps=resolved["n_action_steps"],
                settle_patience=resolved["settle_patience"],
                settle_eps=settle_eps,
            )
            data = attach_rldx_metadata(dict(out.data), resolved)
            return replace(out, data=data)
        except BaseException:
            if not run_started or self._driver.should_restore_reset():
                if primitives is not None and hasattr(primitives, "_vla_desync"):
                    primitives._vla_desync = prev_desync
                self._driver._last_prompt = prev_last_prompt
            raise
        finally:
            self._driver.clear_run()

    def close(self) -> None:
        self._provider.close()


def _resolve_max_chunks_cap() -> int:
    configured = os.environ.get("RLDX_MAX_CHUNKS")
    if configured is None:
        return DEFAULT_RLDX_MAX_CHUNKS_CAP
    try:
        return max(DEFAULT_RLDX_MAX_CHUNKS_CAP, int(configured))
    except ValueError:
        return DEFAULT_RLDX_MAX_CHUNKS_CAP


def build_rldx_providers(
    *,
    driver: RoboCasaActionModelDriver,
    model: ActionModelClient,
    check_cancelled: Callable[[], None] = _noop_cancel,
    get_primitives: Callable[[], Any] | None = None,
) -> tuple[BaseToolProvider, BaseToolProvider]:
    """Build ``rldx_skill`` and ``rldx_arm`` providers backed by :class:`ActionModelProvider`."""
    max_chunks_cap = _resolve_max_chunks_cap()
    configs: tuple[tuple[str, str, type[BaseModel], float | None], ...] = (
        ("rldx_skill", RLDX_SKILL_DESCRIPTION, RldxSkillExtraArgs, None),
        ("rldx_arm", RLDX_ARM_DESCRIPTION, RldxArmExtraArgs, 0.1),
    )
    providers: list[BaseToolProvider] = []
    for tool_name, description, extra_args, default_base_clip in configs:

        def _prepare(
            drv: ActionModelDriver,
            params: Mapping[str, Any],
            *,
            _default_base_clip: float | None = default_base_clip,
        ) -> Any:
            if isinstance(drv, RoboCasaActionModelDriver) and not drv.has_active_run:
                drv.begin_run(
                    prompt=params["prompt"],
                    base_clip=params.get("base_clip", _default_base_clip),
                    force_reset=bool(params.get("force_reset", False)),
                    n_action_steps=int(
                        params.get("n_action_steps", DEFAULT_RLDX_N_ACTION_STEPS)
                    ),
                    settle_patience=int(
                        params.get("settle_patience", _default_settle_patience())
                    ),
                    settle_eps=float(params.get("settle_eps", DEFAULT_RLDX_SETTLE_EPS)),
                )
            return drv.get_policy_observation()

        provider = ActionModelProvider(
            driver=driver,
            model=model,
            tool_name=tool_name,
            check_cancelled=check_cancelled,
            namespace=f"robocasa.{tool_name}",
            description=description,
            max_chunks_default=DEFAULT_RLDX_MAX_CHUNKS,
            max_chunks_cap=max_chunks_cap,
            extra_args=extra_args,
            prepare_input=_prepare,
            decode_actions=driver.decode_actions,
            chunk_context=driver.prediction_scope,
            format_result=driver.format_result,
            preserve_result=False,
        )
        providers.append(
            _RoboCasaRldxToolProvider(
                provider=provider,
                driver=driver,
                default_base_clip=default_base_clip,
                get_primitives=get_primitives,
            )
        )
    return providers[0], providers[1]
