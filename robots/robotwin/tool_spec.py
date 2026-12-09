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
        from robots.robotwin.primitives import step_qpos_updates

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
