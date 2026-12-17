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

from collections.abc import Callable
from contextlib import nullcontext
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.models.lingbot.client import LingBotVLAClient
from components.models.lingbot.contracts import MODEL_SPEC
from components.sim.robotwin.contracts import ROBOTWIN_CAMERA_NAMES
from components.sim.robotwin.wam_client import RoboTwinWAMClient
from robots.robotwin.env_client import RoboTwinEnvClient
from rpent.session.env_capture import CapturingEnvClient
from rpent.tools import ToolResult, tool


def _qmult(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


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
    def completion_fields(
        requested: int, executed: int, status: dict[str, Any]
    ) -> dict[str, Any]:
        """Separate native termination and budget exhaustion from path completion."""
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

    @staticmethod
    def _validate_qpos_updates_request(updates: Any) -> list[dict[str, Any]]:
        if not isinstance(updates, list) or not updates:
            raise ValueError("qpos updates must contain at least one update")
        normalized = []
        for update in updates:
            if not isinstance(update, dict):
                raise TypeError("qpos update must be a mapping")
            arm = update.get("arm")
            if arm not in ("left", "right"):
                raise ValueError("arm must be 'left' or 'right'")
            if update.get("arm_qpos") is None and update.get("gripper") is None:
                raise ValueError("qpos update must set arm_qpos and/or gripper")
            item: dict[str, Any] = {"arm": arm}
            if update.get("arm_qpos") is not None:
                arm_qpos = np.asarray(update["arm_qpos"], dtype=np.float64)
                if arm_qpos.shape != (6,) or not np.isfinite(arm_qpos).all():
                    raise ValueError("arm_qpos must be finite and have shape (6,)")
                item["arm_qpos"] = arm_qpos
            if update.get("gripper") is not None:
                gripper = float(update["gripper"])
                if not np.isfinite(gripper):
                    raise ValueError("gripper must be finite")
                item["gripper"] = gripper
            normalized.append(item)
        return normalized

    def execute_qpos_updates(
        self,
        paths: dict[str, list[dict[str, Any]]] | list[dict[str, Any]],
        progress: dict[str, Any],
    ) -> None:
        """Submit one serial stream or synchronized arm paths, tracking each RPC."""
        if self.env.terminated or self.env.truncated:
            raise RuntimeError("RoboTwin common episode is terminal; reset is required")
        serial = isinstance(paths, list)
        if serial:
            streams = [self._validate_qpos_updates_request(paths)]
        else:
            streams = []
            for arm, path in paths.items():
                updates = self._validate_qpos_updates_request(path)
                if any(u["arm"] != arm for u in updates):
                    raise ValueError("prepared path contains a different arm")
                streams.append(updates)
        requested = max(map(len, streams))
        progress.update(
            action_type="qpos",
            requested_actions=requested,
            attempted_actions=0,
            executed_actions=0,
            episode_status=None,
            pending_step=None,
        )
        for index in range(requested):
            if not serial:
                self._check_cancelled()
            state = self.env.last_info["robot_state"]
            action = np.asarray(state.get("qpos_target14"), dtype=np.float64).copy()
            if action.shape != (14,) or not np.isfinite(action).all():
                raise ValueError(
                    "RoboTwin robot_state.qpos_target14 must be finite and have shape (14,)"
                )
            for path in streams:
                update = path[min(index, len(path) - 1)]
                offset = 0 if update["arm"] == "left" else 7
                if "arm_qpos" in update:
                    action[offset : offset + 6] = update["arm_qpos"]
                if "gripper" in update:
                    action[offset + 6] = update["gripper"]
            progress["attempted_actions"] += 1
            progress["pending_step"] = index
            obs, _, _, _, info = self.env.step(action, action_type="qpos")
            if self._recording and isinstance(obs, dict) and "main_images" in obs:
                self.record_frame(obs["main_images"])
            count = (
                int(info.get("executed_actions", 0))
                if serial
                else info["executed_actions"]
            )
            if not serial and (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer))
                or count not in (0, 1)
            ):
                raise ValueError(
                    "one native step must confirm executed_actions as integer 0 or 1"
                )
            progress["executed_actions"] += int(count)
            progress["episode_status"] = info["episode_status"]
            progress["pending_step"] = None
            if (not serial and count == 0) or self.env.terminated or self.env.truncated:
                break
        if progress["episode_status"] is None:
            raise RuntimeError("RoboTwin qpos composition executed no updates")

    def apply_qpos_updates(
        self,
        updates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compose qpos waypoint actions from the latest robot state."""
        progress: dict[str, Any] = {}
        self.execute_qpos_updates(updates, progress)
        return {
            key: progress[key]
            for key in (
                "action_type",
                "requested_actions",
                "executed_actions",
                "episode_status",
            )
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
                **self.completion_fields(
                    requested=1, executed=executed, status=info["episode_status"]
                ),
                "action_type": action_type,
                "episode_status": info["episode_status"],
            }
        )

    @tool(requires_action_model=True)
    def lingbot_act(
        self,
        *,
        chunks: Annotated[int, Field(ge=1, json_schema_extra={"default": 4})] = 4,
        use_length: Annotated[
            int, Field(json_schema_extra={"default": 50, "const": 50})
        ] = 50,
        prompt: str | None = None,
    ) -> ToolResult:
        """Run LingBot-VLA eef16 actions using the native task instruction. The optional prompt is recorded but never sent to the policy."""
        if int(chunks) < 1:
            raise ValueError("chunks must be at least 1")
        if int(use_length) != MODEL_SPEC.use_length:
            raise ValueError(
                f"RoboTwin LingBot requires use_length={MODEL_SPEC.use_length}"
            )
        return self._policy_act(
            chunks=int(chunks),
            use_length=MODEL_SPEC.use_length,
            prompt=prompt,
            action_type="ee",
            override_prompt=False,
        )

    @tool(requires_action_model=True)
    def wam_act(
        self,
        prompt: Annotated[str, Field(min_length=1)] | None = None,
        *,
        max_chunks: Annotated[int, Field(strict=True, ge=1, le=4)] = 1,
    ) -> ToolResult:
        """Execute bounded action chunks from the selected WAM on current observations. Omit prompt for the native task, or supply a subtask for this call. Inspect the resulting state before continuing; predictions do not establish task success.

        Args:
            prompt: Concrete instruction for this call; omit or null for the native task.
            max_chunks: One to four predictions before planner feedback (default 1).
        """
        if type(max_chunks) is not int or not 1 <= max_chunks <= 4:
            raise ValueError("max_chunks must be an integer between 1 and 4")
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError("prompt must be a non-empty instruction or null")
        return self._policy_act(
            chunks=max_chunks,
            use_length=None,
            prompt=prompt,
            action_type=self.model.action_type,
            override_prompt=True,
        )

    def _policy_act(
        self,
        *,
        chunks: int,
        use_length: int | None,
        prompt: str | None,
        action_type: str,
        override_prompt: bool,
    ) -> ToolResult:
        executed = 0
        requested = chunks * use_length if use_length is not None else 0
        native_prompt = None
        for _ in range(int(chunks)):
            self._check_cancelled()
            status = self.env.last_info["episode_status"]
            step_lim = status.get("step_lim")
            budget_exhausted = step_lim is not None and int(
                status.get("take_action_cnt", 0)
            ) >= int(step_lim)
            if status.get("eval_success") is True or budget_exhausted:
                break
            observation = self._build_lingbot_observation()
            if self.policy_kind == "wam" and self.model.history_length:
                observation["qpos_history"] = self.env.qpos_history
            if override_prompt and prompt is not None:
                observation["task_language"] = prompt
            native_prompt = observation["task_language"]
            prediction = (
                self.env.prediction(native_prompt)
                if isinstance(self.env, CapturingEnvClient)
                else nullcontext()
            )
            with prediction:
                actions = (
                    self.model.predict(observation)
                    if self.policy_kind == "wam"
                    else self.model.infer(observation)
                )
                if use_length is not None:
                    actions = actions[:use_length]
                else:
                    requested += len(actions)
                self._check_cancelled()
                payload, _, _, _, info = self.env.chunk_step(
                    actions,
                    action_type=action_type,
                    return_all_frames=self._recording
                    and self.env.execution_capabilities.get("chunk_step_all_frames")
                    is True,
                )
            if self._recording and isinstance(payload, dict) and "frames" in payload:
                for frame in payload["frames"]:
                    self.record_frame(frame["observation"]["head_camera"]["rgb"])
            count = int(info.get("executed_actions", 0))
            executed += count
            self.policy_actions += count
            self.native_actions += count
            self._check_cancelled()
        status = self.env.last_info["episode_status"]
        return ToolResult(
            data={
                **self.completion_fields(
                    requested=requested, executed=executed, status=status
                ),
                "success": True,
                "prompt": native_prompt,
                "agent_prompt_ignored": prompt is not None and not override_prompt,
                "ignored_agent_prompt": prompt if not override_prompt else None,
                "episode_status": status,
            }
        )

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
        if int(substeps) < 0:
            raise ValueError("substeps must be non-negative")
        self._check_cancelled()
        state = self.env.last_info["robot_state"]
        if quat is None:
            key = "left_eef_pose" if arm == "left" else "right_eef_pose"
            quat = np.asarray(state[key], dtype=np.float64)[3:].tolist()
        target = np.asarray([*xyz, *quat], dtype=np.float64)
        planned = self.env.plan_arm_path(arm, target)
        self._check_cancelled()
        if planned["status"] != "Success" or planned.get("position") is None:
            return ToolResult(
                data={
                    "completed": False,
                    "requested_steps": 0,
                    "executed_steps": 0,
                    "stop_reason": "plan_failed",
                    "success": False,
                    "plan_status": planned["status"],
                    "hint": "target may be unreachable or in collision",
                }
            )
        path = np.asarray(planned["position"], dtype=np.float64)
        if substeps == 1:
            path = path[-1:]
        elif substeps >= 2 and len(path) > substeps:
            indices = np.linspace(0, len(path) - 1, substeps).astype(int)
            path = path[indices]
        updates = [
            {"arm": arm, "arm_qpos": waypoint, "gripper": gripper} for waypoint in path
        ]
        execution = self.apply_qpos_updates(updates)
        executed = int(execution.get("executed_actions", 0))
        self.native_actions += executed
        self._check_cancelled()
        status = execution["episode_status"]
        final = self.env.last_info["robot_state"]
        key = "left_eef_pose" if arm == "left" else "right_eef_pose"
        final_pose = np.asarray(final[key], dtype=np.float64)
        return ToolResult(
            data={
                **execution,
                **self.completion_fields(
                    requested=len(updates), executed=executed, status=status
                ),
                "success": True,
                "plan_status": planned["status"],
                "waypoints": len(path),
                "final_eef_xyz": final_pose[:3].tolist(),
                "final_dist_m": float(
                    np.linalg.norm(final_pose[:3] - np.asarray(xyz, dtype=np.float64))
                ),
            }
        )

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
            quat=_qmult(world_z, pose[3:]).tolist(),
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
        self.native_actions += executed
        self._check_cancelled()
        status = execution["episode_status"]
        now = self.env.last_info["robot_state"]
        return ToolResult(
            data={
                **execution,
                **self.completion_fields(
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
