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

from collections.abc import Callable
from typing import Any

import numpy as np

from components.tools.move_to import ExecutionFeedback, MoveToSpec, PlanResult, Pose


def validate_qpos_updates_request(updates: Any) -> list[dict[str, Any]]:
    """Validate and normalize a non-empty list of RoboTwin arm/gripper qpos updates."""
    if not isinstance(updates, list) or not updates:
        raise ValueError("qpos updates must contain at least one update")
    normalized: list[dict[str, Any]] = []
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


def step_qpos_updates(
    env: Any,
    updates: list[dict[str, Any]],
    *,
    check_cancelled: Callable[[], None] | None = None,
    on_step: Callable[[Any, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Compose and execute sequential 14-D qpos updates on a RoboTwin environment."""
    if env.terminated or env.truncated:
        raise RuntimeError("RoboTwin common episode is terminal; reset is required")
    validated = validate_qpos_updates_request(updates)
    executed = 0
    episode_status: dict[str, Any] | None = None
    for update in validated:
        if check_cancelled is not None:
            check_cancelled()
        state = env.last_info["robot_state"]
        qpos_target14 = np.asarray(state.get("qpos_target14"), dtype=np.float64)
        if qpos_target14.shape != (14,) or not np.isfinite(qpos_target14).all():
            raise ValueError(
                "RoboTwin robot_state.qpos_target14 must be finite and have shape (14,)"
            )
        action = qpos_target14.copy()
        offset = 0 if update["arm"] == "left" else 7
        if "arm_qpos" in update:
            action[offset : offset + 6] = update["arm_qpos"]
        if "gripper" in update:
            action[offset + 6] = update["gripper"]
        obs, _, _, _, info = env.step(action, action_type="qpos")
        if on_step is not None:
            on_step(obs, info)
        executed += int(info.get("executed_actions", 0))
        episode_status = info["episode_status"]
        if env.terminated or env.truncated:
            break
    if episode_status is None:
        raise RuntimeError("RoboTwin qpos composition executed no updates")
    return {
        "action_type": "qpos",
        "requested_actions": len(validated),
        "executed_actions": executed,
        "episode_status": episode_status,
    }


class RoboTwinPlannedAdapter:
    """Adapt a RoboTwin environment to ``PlannedMotionAdapter``."""

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None] | None = None,
        on_step: Callable[[Any, dict[str, Any]], None] | None = None,
    ) -> None:
        """Bind a RoboTwin environment and optional per-step execution hook."""
        self._env = env
        self._check_cancelled = check_cancelled
        self._on_step = on_step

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
        execution = step_qpos_updates(
            self._env,
            updates,
            check_cancelled=self._check_cancelled,
            on_step=self._on_step,
        )
        return ExecutionFeedback(
            requested_steps=len(updates),
            executed_steps=int(execution.get("executed_actions", 0)),
            episode_ended=bool(self._env.terminated or self._env.truncated),
            details=execution,
        )

    def check_cancelled(self) -> None:
        """Check the owning tool cancellation boundary."""
        if self._check_cancelled is not None:
            self._check_cancelled()


ROBOTWIN_MOVE_TO_SPEC = MoveToSpec(
    mode="planned",
    arms=("left", "right"),
    frame_id="world",
    quat_order="wxyz",
    orientation_mode="quat",
    pos_tol_m=0.02,
    rot_tol_rad=0.1,
    substeps=25,
    bind_adapter=RoboTwinPlannedAdapter,
)


def get_tool_specs() -> dict[str, Any]:
    """Return RoboTwin's declarative tool specs."""
    return {"move_to": ROBOTWIN_MOVE_TO_SPEC}
