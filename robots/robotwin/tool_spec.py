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

"""RoboTwin declarative tool specs and ``move_to`` runtime adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from components.tools.move_to import ExecutionFeedback, MoveToSpec, PlanResult, Pose


def _noop() -> None:
    """No-op default cancellation callback."""


class RoboTwinPlannedAdapter:
    """Adapt a RoboTwin environment to ``PlannedMotionAdapter``."""

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None] = _noop,
        apply_updates: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> None:
        """Bind a RoboTwin environment and optional primitive execution hooks."""
        self._env = env
        self._check_cancelled = check_cancelled
        self._apply_updates = apply_updates

    def get_pose(self, arm: str) -> Pose:
        """Return the current ``Pose`` (``xyz`` + ``wxyz``) for ``arm``."""
        state = self._env.last_info["robot_state"]
        raw = np.asarray(state[f"{arm}_eef_pose"], dtype=np.float64)
        return Pose(xyz=raw[:3], quat_wxyz=raw[3:])

    def plan_path(self, arm: str, target_pose_wxyz: np.ndarray) -> PlanResult:
        """Plan a joint-space path with RoboTwin's native arm planner."""
        planned = self._env.plan_arm_path(arm, target_pose_wxyz)
        path = planned.get("position")
        return PlanResult(
            status=str(planned["status"]),
            path=None if path is None else np.asarray(path, dtype=np.float64),
            reason=planned.get("reason"),
        )

    def execute_path(
        self,
        arm: str,
        waypoints: np.ndarray,
        *,
        gripper: float | str | None,
    ) -> ExecutionFeedback:
        """Execute resampled joint waypoints via RoboTwin qpos updates."""
        updates = [
            {"arm": arm, "arm_qpos": waypoint, "gripper": gripper}
            for waypoint in waypoints
        ]
        execution = (
            self._apply_updates(updates)
            if self._apply_updates is not None
            else self._step_qpos_updates(updates)
        )
        return ExecutionFeedback(
            requested_steps=len(updates),
            executed_steps=int(execution.get("executed_actions", 0)),
            episode_ended=bool(self._env.terminated or self._env.truncated),
            details=execution,
        )

    def _step_qpos_updates(self, updates: list[dict[str, Any]]) -> dict[str, Any]:
        """Apply sequential 14-D qpos updates directly on the environment until done."""
        if self._env.terminated or self._env.truncated:
            raise RuntimeError("RoboTwin common episode is terminal; reset is required")
        executed = 0
        episode_status: dict[str, Any] | None = None
        for update in updates:
            state = self._env.last_info["robot_state"]
            action = np.asarray(state["qpos_target14"], dtype=np.float64).copy()
            offset = 0 if update["arm"] == "left" else 7
            action[offset : offset + 6] = update["arm_qpos"]
            if update["gripper"] is not None:
                action[offset + 6] = float(update["gripper"])
            _, _, _, _, info = self._env.step(action, action_type="qpos")
            executed += int(info.get("executed_actions", 0))
            episode_status = info["episode_status"]
            if self._env.terminated or self._env.truncated:
                break
        return {
            "action_type": "qpos",
            "requested_actions": len(updates),
            "executed_actions": executed,
            "episode_status": episode_status,
        }

    def check_cancelled(self) -> None:
        """Check the owning tool cancellation boundary."""
        self._check_cancelled()


def bind_move_to_adapter(
    *,
    env: Any,
    check_cancelled: Callable[[], None] = _noop,
    apply_updates: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> RoboTwinPlannedAdapter:
    """Build a :class:`RoboTwinPlannedAdapter` for ``RoboTwinPrimitives`` or standalone use."""
    return RoboTwinPlannedAdapter(
        env=env,
        check_cancelled=check_cancelled,
        apply_updates=apply_updates,
    )


def replay_robotwin_actions(env: Any, actions: Sequence[dict[str, Any]]) -> None:
    """Replay recorded RoboTwin ``ee``/``qpos`` entries via grouped ``chunk_step``."""
    if not actions:
        return
    prefix = "robotwin.action."
    batch_size = 64
    idx = 0
    while idx < len(actions) and not (env.terminated or env.truncated):
        fmt = str(actions[idx].get("format") or "")
        if not fmt.startswith(prefix):
            raise ValueError(f"expected '{prefix}*', got {fmt!r}")
        action_type = fmt[len(prefix) :]
        batch: list[np.ndarray] = []
        while (
            idx < len(actions)
            and len(batch) < batch_size
            and actions[idx].get("format") == fmt
        ):
            batch.append(np.asarray(actions[idx]["data"], dtype=np.float64))
            idx += 1
        env.chunk_step(
            np.stack(batch, axis=0),
            action_type=action_type,
            return_all_frames=False,
        )


ROBOTWIN_MOVE_TO_SPEC = MoveToSpec(
    mode="planned",
    arms=("left", "right"),
    frame_id="world",
    quat_order="wxyz",
    orientation_mode="quat",
    pos_tol_m=0.02,
    rot_tol_rad=0.1,
    substeps=25,
    bind_adapter=bind_move_to_adapter,
    replay_actions=replay_robotwin_actions,
    scene_arg_keys=("task_name", "task_config", "seed", "max_episode_steps"),
    obs_eef_xyz_path=("robot_state", "{arm}_eef_pose"),
)


def get_tool_specs() -> dict[str, Any]:
    """Return RoboTwin's declarative tool specs."""
    return {"move_to": ROBOTWIN_MOVE_TO_SPEC}
