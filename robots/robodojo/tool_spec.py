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


def public_robodojo_status(status: dict[str, Any]) -> dict[str, Any]:
    """Filter RoboDojo episode status to public budget counters and success flag."""
    from components.sim.robodojo.access import public_episode_budget

    result: dict[str, Any] = dict(public_episode_budget(status))
    if "success" in status:
        result["success"] = status["success"]
    return result


def execute_robodojo_updates(
    env: Any,
    updates: Sequence[Any],
    *,
    check_cancelled: Callable[[], None] | None = None,
    step_fn: Callable[[Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute sequential RoboDojo updates with cancellation, sync, and budget handling."""
    from robots.robodojo.env_client import ActionRejected, ExecutionSyncError
    from rpent.tools.toolkit import ToolCancelled

    executed = 0
    status = env.get_status()
    reason: str | None = None
    error: str | None = None
    uncertain = False
    episode_ended = bool(env.episode_ended)
    for update in updates:
        if (
            episode_ended
            or status.get("success") is True
            or status["step"] >= status["step_limit"]
        ):
            break
        try:
            if check_cancelled is not None:
                check_cancelled()
            if step_fn is not None:
                result = step_fn(update)
            else:
                result = env.step_joint_update(**update)
        except ToolCancelled as exc:
            reason, error = "cancelled", str(exc)
            env.pause_execution()
            break
        except ActionRejected as exc:
            reason, error = "rejected", str(exc)
            break
        except ExecutionSyncError as exc:
            if exc.feedback is not None:
                executed += int(exc.feedback["executed_actions"])
                status = exc.feedback["episode_status"]
                episode_ended = bool(
                    exc.feedback["terminated"] or exc.feedback["truncated"]
                )
            uncertain = exc.execution_uncertain
            reason, error = (
                ("execution_unknown" if uncertain else "synchronization_lost"),
                str(exc),
            )
            break
        except Exception as exc:
            # A timed-out mutation may have executed remotely. Do not retry
            # it or claim that only the acknowledged actions took place.
            reason = "execution_unknown"
            error = str(exc)
            uncertain = True
            break
        count = int(result["executed_actions"])
        executed += count
        status = result["episode_status"]
        episode_ended = bool(result["terminated"] or result["truncated"])
        if episode_ended:
            break
        if count != 1:
            reason, error = "runtime_failure", "Native action was not executed"
            break
    completed = (
        executed == len(updates) and error is None and reason != "runtime_failure"
    )
    if reason is None:
        reason = (
            "native_success"
            if status.get("success") is True
            else "budget_exhausted"
            if status["step"] >= status["step_limit"]
            else "episode_end"
            if episode_ended
            else "completed"
        )
    return {
        "success": error is None and reason != "runtime_failure",
        "completed": completed,
        "requested_steps": len(updates),
        "executed_steps": executed,
        "requested_actions": len(updates),
        "executed_actions": executed,
        "stop_reason": reason,
        "episode_status": public_robodojo_status(status),
        "episode_ended": bool(
            episode_ended
            or status.get("success") is True
            or status["step"] >= status["step_limit"]
        ),
        **({"error": error, "execution_uncertain": uncertain} if error else {}),
        **(
            {"code": "tool_cancelled", "interrupted": True}
            if reason == "cancelled"
            else {}
        ),
    }


class RoboDojoPlannedAdapter:
    """Adapt a RoboDojo environment to ``PlannedMotionAdapter``."""

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None] | None = None,
    ) -> None:
        """Bind a RoboDojo environment and optional cancellation hook."""
        self._env = env
        self._check_cancelled = check_cancelled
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
        execution = execute_robodojo_updates(
            self._env,
            updates,
            check_cancelled=self._check_cancelled,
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

    def check_cancelled(self) -> None:
        """Check the owning tool cancellation boundary unless execution captured it."""
        if self._cancel_handled:
            self._cancel_handled = False
            return
        if self._check_cancelled is not None:
            self._check_cancelled()


ROBODOJO_MOVE_TO_SPEC = MoveToSpec(
    mode="planned",
    arms=("left", "right"),
    frame_id="world",
    quat_order="wxyz",
    orientation_mode="quat",
    pos_tol_m=0.02,
    rot_tol_rad=0.1,
    substeps=25,
    bind_adapter=RoboDojoPlannedAdapter,
)


def get_tool_specs() -> dict[str, Any]:
    """Return RoboDojo's declarative tool specs."""
    return {"move_to": ROBODOJO_MOVE_TO_SPEC}
