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

"""RoboDojo declarative tool specs and ``move_to`` runtime adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from components.tools.move_to import ExecutionFeedback, MoveToSpec, PlanResult, Pose


def _noop() -> None:
    """No-op default cancellation callback."""


class RoboDojoPlannedAdapter:
    """Adapt a RoboDojo environment to ``PlannedMotionAdapter``."""

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None] = _noop,
        execute_updates: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> None:
        """Bind a RoboDojo environment and optional primitive execution hooks."""
        self._env = env
        self._check_cancelled = check_cancelled
        self._execute_updates = execute_updates
        self._cancel_handled = False

    def get_pose(self, arm: str) -> Pose:
        """Return the current ``Pose`` (``xyz`` + ``wxyz``) for ``arm``."""
        raw = np.asarray(self._env.get_motion_state()[f"{arm}_eef_pose"], dtype=float)
        return Pose(xyz=raw[:3], quat_wxyz=raw[3:])

    def plan_path(self, arm: str, target_pose_wxyz: np.ndarray) -> PlanResult:
        """Plan a joint-space path with RoboDojo's native arm planner."""
        planned = self._env.plan_arm_path(
            arm, np.asarray(target_pose_wxyz, dtype=float).tolist()
        )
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
        """Execute resampled joint waypoints via RoboDojo joint updates."""
        self._cancel_handled = False
        updates = [
            {"arm": arm, "arm_qpos": waypoint.tolist(), "gripper": gripper}
            for waypoint in waypoints
        ]
        execution = (
            self._execute_updates(updates)
            if self._execute_updates is not None
            else self._step_joint_updates(updates)
        )
        if execution.get("interrupted") or execution.get("stop_reason") == "cancelled":
            self._cancel_handled = True
        return ExecutionFeedback(
            requested_steps=len(updates),
            executed_steps=int(execution.get("executed_steps", 0)),
            episode_ended=bool(execution.get("episode_ended", False)),
            failed=bool(
                execution.get("error") is not None
                or execution.get("stop_reason") == "runtime_failure"
            ),
            details=execution,
        )

    def _step_joint_updates(self, updates: list[dict[str, Any]]) -> dict[str, Any]:
        """Apply sequential joint updates directly on the environment until done."""
        from robots.robodojo.env_client import ActionRejected, ExecutionSyncError

        executed = 0
        episode_status = self._env.get_status()
        episode_ended = bool(
            self._env.episode_ended
            or episode_status.get("success") is True
            or episode_status["step"] >= episode_status["step_limit"]
        )
        stop_reason: str | None = None
        error: str | None = None
        for update in updates:
            if episode_ended:
                break
            self._check_cancelled()
            try:
                result = self._env.step_joint_update(**update)
            except ActionRejected as exc:
                stop_reason, error = "rejected", str(exc)
                break
            except ExecutionSyncError as exc:
                if exc.feedback is not None:
                    executed += int(exc.feedback["executed_actions"])
                    episode_status = exc.feedback["episode_status"]
                    episode_ended = bool(
                        exc.feedback["terminated"] or exc.feedback["truncated"]
                    )
                stop_reason = (
                    "execution_unknown"
                    if exc.execution_uncertain
                    else "synchronization_lost"
                )
                error = str(exc)
                break
            count = int(result["executed_actions"])
            executed += count
            episode_status = result["episode_status"]
            episode_ended = bool(
                result["terminated"]
                or result["truncated"]
                or episode_status.get("success") is True
                or episode_status["step"] >= episode_status["step_limit"]
            )
            if episode_ended:
                break
            if count != 1:
                stop_reason, error = "runtime_failure", "Native action was not executed"
                break
        return {
            "requested_steps": len(updates),
            "executed_steps": executed,
            "episode_ended": episode_ended,
            "episode_status": episode_status,
            "stop_reason": stop_reason,
            "error": error,
        }

    def check_cancelled(self) -> None:
        """Check the owning tool cancellation boundary unless execution captured it."""
        if self._cancel_handled:
            self._cancel_handled = False
            return
        self._check_cancelled()


def bind_move_to_adapter(
    *,
    env: Any,
    check_cancelled: Callable[[], None] = _noop,
    execute_updates: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> RoboDojoPlannedAdapter:
    """Build a :class:`RoboDojoPlannedAdapter` for ``RoboDojoPrimitives`` or standalone use."""
    return RoboDojoPlannedAdapter(
        env=env,
        check_cancelled=check_cancelled,
        execute_updates=execute_updates,
    )


def replay_robodojo_actions(env: Any, actions: Sequence[dict[str, Any]]) -> None:
    """Replay recorded ``robodojo.action.*`` entries via ``env.step``."""
    prefix = "robodojo.action."
    for item in actions:
        if env.episode_ended:
            break
        fmt = str(item.get("format") or "")
        if not fmt.startswith(prefix):
            raise ValueError(f"expected '{prefix}*', got {fmt!r}")
        env.step(item["data"])


ROBODOJO_MOVE_TO_SPEC = MoveToSpec(
    mode="planned",
    arms=("left", "right"),
    frame_id="world",
    quat_order="wxyz",
    orientation_mode="quat",
    pos_tol_m=0.02,
    rot_tol_rad=0.1,
    substeps=25,
    bind_adapter=bind_move_to_adapter,
    replay_actions=replay_robodojo_actions,
    scene_arg_keys=(
        "task",
        "layout",
        "seed",
        "env_cfg_type",
        "max_episode_steps",
        "random",
    ),
    obs_eef_xyz_path=("state", "{arm}_ee_pose"),
)


def get_tool_specs() -> dict[str, Any]:
    """Return RoboDojo's declarative tool specs."""
    return {"move_to": ROBODOJO_MOVE_TO_SPEC}
