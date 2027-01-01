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

"""RLDX-1 closed-loop grasp/contact skill for the RoboCasa agent."""

from __future__ import annotations

import os
from collections import deque
from typing import Any

import imageio.v2 as imageio
import numpy as np

from components.models.rldx.client import RLDXRequest
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ChunkOutcome,
    step_actions_with_cancel,
)
from rpent.utils.logging import get_logger

logger = get_logger("rldx_skill")


class RLDXSkill:
    # RoboCasa365 evaluation renders the three VLA cameras at 256 instead of
    # create_env's 128 default. Evaluation observations and primitive output
    # are byte-identical at this resolution.
    VLA_OBS_RES = 256

    def __init__(
        self,
        env_client: Any,
        vla_client: Any = None,
        check_cancelled: Any = None,
        action_model: ActionModelProvider | None = None,
    ) -> None:
        self.env = env_client
        self._vla_client = vla_client
        self._check_cancelled = check_cancelled
        self._action_model = action_model
        self._vdi: np.ndarray | None = None
        self._hist: deque[dict[str, Any]] | None = None
        self._unmap: Any = None
        self._last_prompt: str | None = None
        self._last_run_committed: bool = False
        self._video_dir = os.environ.get("RLDX_VIDEO_DIR") or None
        self._video_fps = int(os.environ.get("RLDX_VIDEO_FPS", "20"))
        self._video_idx = 0
        self._frames: list[np.ndarray] | None = None

    @property
    def last_run_committed(self) -> bool:
        """Whether the most recent ``run()`` committed state to the env or VLA."""
        return self._last_run_committed

    def _load(self) -> None:
        if self._vdi is not None:
            return
        mod = self._vla_client.get_modality_config()
        self._vdi = np.asarray(mod["video_delta_indices"])
        self._hist = deque(maxlen=mod["hist_maxlen"])
        logger.info(
            "modality loaded via RPC; video_delta_indices=%s hist_maxlen=%s",
            self._vdi.tolist(),
            self._hist.maxlen,
        )

    def _raw_frame(self, task_text: str) -> dict[str, Any]:
        e = self.env
        o = e.current_raw_obs
        r = self.VLA_OBS_RES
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
            "video.robot0_agentview_left": e.render_camera(
                "robot0_agentview_left", height=r, width=r
            ).astype(np.uint8),
            "video.robot0_agentview_right": e.render_camera(
                "robot0_agentview_right", height=r, width=r
            ).astype(np.uint8),
            "video.robot0_eye_in_hand": e.render_camera(
                "robot0_eye_in_hand", height=r, width=r
            ).astype(np.uint8),
            "annotation.human.task_description": task_text,
        }

    def _seed_hist(self, task_text: str) -> None:
        assert self._hist is not None
        frame = self._raw_frame(task_text)
        self._hist.clear()
        for _ in range(self._hist.maxlen or 1):
            self._hist.append(frame)

    def _record_frame(self, task_text: str) -> None:
        assert self._hist is not None
        self._hist.append(self._raw_frame(task_text))

    def _capture_video_frame(self) -> None:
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
            logger.info("wrote video (%d frames) -> %s", len(self._frames), path)
        except Exception as exc:
            logger.warning("video write failed: %s", exc)
            path = None
        self._frames = None
        return path

    def _build_obs(self, task_text: str) -> dict[str, Any]:
        assert self._hist is not None and self._vdi is not None
        buf = list(self._hist)
        idx = [max(0, min(len(buf) - 1, len(buf) + int(d) - 1)) for d in self._vdi]
        cur = buf[-1]
        obs: dict[str, Any] = {}
        for k, v in cur.items():
            if k.startswith("video."):
                obs[k] = np.stack([buf[j][k] for j in idx], axis=0)[None]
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
        mode: Any,
    ) -> Any:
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
                "action.control_mode": np.asarray(mode, np.float64).reshape(-1),
            }
        )
        return self.env.reassemble_env_action(ad)

    def _grasp_contact(self) -> tuple[bool, str | None]:
        return self.env.grasp_contact()

    def run(
        self,
        prompt: str,
        max_chunks: int = 15,
        n_action_steps: int = 8,
        base_clip: float | None = None,
        settle_eps: float = 0.012,
        settle_patience: int = 2,
        force_reset: bool = False,
        recording: bool = False,
        record_frame: Any = None,
    ) -> dict[str, Any]:
        """Drive RLDX-1 closed-loop for up to ``max_chunks`` chunks."""
        if self._action_model is None:
            raise RuntimeError("No action model is configured for RLDXSkill")
        self._load()
        self._frames = [] if self._video_dir is not None else None
        prev_last_prompt = self._last_prompt
        new_task = bool(force_reset) or prompt != self._last_prompt
        self._last_prompt = prompt
        self._last_run_committed = False
        if new_task or not self._hist:
            self._seed_hist(prompt)

        pending_reset = new_task
        sent_reset = False
        reset_completed = False
        base0 = np.asarray(self.env.current_raw_obs["robot0_base_pos"], np.float64)[
            :2
        ].copy()
        eef_prev = np.asarray(self.env.eef_pos, np.float64).copy()
        grip_prev = float(self.env.gripper_qpos[0])
        eef_min_z = float(eef_prev[2])
        peak_lift = 0.0
        applied = 0
        settled = 0
        grasp_ever = False
        grasp_obj: str | None = None
        last_cmd_close = False
        pending_closes: list[bool] = []

        def _prepare_input() -> RLDXRequest:
            nonlocal pending_reset, sent_reset
            reset_flag = pending_reset
            if pending_reset:
                pending_reset = False
                sent_reset = True
            return RLDXRequest(self._build_obs(prompt), {"reset_memory": [reset_flag]})

        def _decode_actions(prediction: dict[str, Any]) -> list[Any]:
            nonlocal pending_closes, sent_reset, reset_completed
            if sent_reset:
                sent_reset = False
                reset_completed = True
                self._last_run_committed = True
            horizon = prediction["action.gripper_close"].shape[1]
            eef_pos = np.asarray(prediction["action.end_effector_position"])[0]
            eef_rot = np.asarray(prediction["action.end_effector_rotation"])[0]
            grip = np.asarray(prediction["action.gripper_close"])[0]
            base = np.asarray(prediction["action.base_motion"])[0]
            mode = np.asarray(prediction["action.control_mode"])[0]
            actions: list[Any] = []
            pending_closes = []
            for step in range(min(n_action_steps, horizon)):
                bm = (
                    np.clip(base[step], -base_clip, base_clip)
                    if base_clip is not None
                    else base[step]
                )
                pending_closes.append(
                    float(np.asarray(grip[step]).reshape(-1)[0]) >= 0.5
                )
                actions.append(
                    self._build_env_action(
                        eef_pos[step], eef_rot[step], grip[step], bm, mode[step]
                    )
                )
            return actions

        def _execute_actions(actions: Any) -> ChunkOutcome:
            nonlocal applied, grasp_ever, grasp_obj, last_cmd_close
            nonlocal eef_min_z, peak_lift, settled, eef_prev, grip_prev
            step_idx = 0

            def _step_one(action: Any) -> None:
                nonlocal applied, last_cmd_close, step_idx
                if step_idx < len(pending_closes):
                    last_cmd_close = pending_closes[step_idx]
                step_idx += 1
                self.env.step(action)
                self._last_run_committed = True
                if recording and record_frame is not None:
                    record_frame()
                applied += 1
                self._record_frame(prompt)
                self._capture_video_frame()

            outcome = step_actions_with_cancel(
                actions, _step_one, check_cancelled=self._check_cancelled
            )
            g_now, g_obj = self._grasp_contact()
            if g_now:
                grasp_ever = True
                grasp_obj = grasp_obj or g_obj
            if self.env.check_success():
                return ChunkOutcome(outcome.steps_executed, terminated=True)
            eef_now = np.asarray(self.env.eef_pos, np.float64)
            grip_now = float(self.env.gripper_qpos[0])
            eef_min_z = min(eef_min_z, float(eef_now[2]))
            peak_lift = max(peak_lift, float(eef_now[2] - eef_min_z))
            if (
                float(np.linalg.norm(eef_now - eef_prev)) < settle_eps
                and abs(grip_now - grip_prev) < 0.003
            ):
                settled += 1
                if settled >= settle_patience:
                    return ChunkOutcome(
                        outcome.steps_executed, stopped=True, stop_detail="settled"
                    )
            else:
                settled = 0
            eef_prev = eef_now.copy()
            grip_prev = grip_now
            return ChunkOutcome(outcome.steps_executed)

        try:
            run_result = self._action_model.run(
                prepare_input=_prepare_input,
                decode_actions=_decode_actions,
                execute_actions=_execute_actions,
                max_chunks=max_chunks,
                capture_label=prompt,
            )
        except BaseException:
            if applied == 0 and not reset_completed:
                self._last_prompt = prev_last_prompt
            self._frames = None
            raise

        if run_result.terminated:
            status = "success"
        elif (
            run_result.stop_reason == "stopped" and run_result.stop_detail == "settled"
        ):
            status = "settled"
        elif run_result.stop_reason == "empty_actions":
            status = "empty_actions"
        else:
            status = "cap"

        grip = float(self.env.gripper_qpos[0])
        base1 = np.asarray(self.env.current_raw_obs["robot0_base_pos"], np.float64)[:2]
        grasp_now, gobj_now = self._grasp_contact()
        held_apart = bool(last_cmd_close and 0.004 < grip < 0.039)
        grasped_now = bool(grasp_now or held_apart)
        result: dict[str, Any] = {
            "ok": status != "empty_actions",
            "prompt": prompt,
            "status": status,
            "chunks": run_result.chunks_executed,
            "steps_applied": run_result.steps_executed,
            "grasped": grasped_now,
            "grasp_detected": bool(grasp_ever or grasped_now),
            "grasp_contact": bool(grasp_now),
            "held_apart": held_apart,
            "grasp_obj": gobj_now or grasp_obj,
            "gripper_qpos": round(grip, 3),
            "peak_lift": round(peak_lift, 3),
            "base_clip": base_clip,
            "base_drift": round(float(np.linalg.norm(base1 - base0)), 3),
        }
        if video_path := self._flush_video():
            result["video"] = video_path
        self._video_idx += 1
        return result

    def reset(self) -> None:
        target = (
            self._action_model if self._action_model is not None else self._vla_client
        )
        if target is not None:
            try:
                target.reset()
            except Exception:
                logger.warning(
                    "VLA reset RPC failed; RLDX memory/RTC state may "
                    "not be reset for the next task",
                    exc_info=True,
                )
        self._last_prompt = None
        self._last_run_committed = False
        self._frames = None
        if self._hist is not None:
            self._hist.clear()
