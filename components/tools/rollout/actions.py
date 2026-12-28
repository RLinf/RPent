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

"""Validated, ordered physical actions. One completed item yields at most one observation."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from components.tools.rollout.store import view_image_pairs
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from components.tools.rollout.adapter import RobotAdapter
    from components.tools.rollout.store import ObservationStore

logger = get_logger(__name__)

Vector3 = Annotated[list[float], Field(min_length=3, max_length=3)]


class MoveAction(BaseModel):
    """One absolute grasp TCP target; omitted parts keep measured values."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "anyOf": [
                {"required": ["xyz"], "properties": {"xyz": {"type": "array"}}},
                {
                    "required": ["orientation_rpy"],
                    "properties": {"orientation_rpy": {"type": "array"}},
                },
            ]
        },
    )
    action: Literal["move_to"]
    xyz: Vector3 | None = Field(
        default=None,
        description="Absolute grasp TCP xyz in the selected general frame, metres.",
    )
    orientation_rpy: Vector3 | None = Field(
        default=None,
        description="Absolute grasp TCP fixed-axis XYZ roll,pitch,yaw, radians; Rz@Ry@Rx.",
    )

    @model_validator(mode="after")
    def require_target(self):
        if self.xyz is None and self.orientation_rpy is None:
            raise ValueError("move_to needs xyz, orientation_rpy, or both")
        return self


class GripperAction(BaseModel):
    """One normalized gripper target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["set_gripper"]
    opening: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="0 closed, 1 fully open; contact is not proof of grasp.",
        ),
    ]


class ArmMove(MoveAction):
    arm: Literal["left", "right"]


class ArmGripper(GripperAction):
    arm: Literal["left", "right"]


Action = Annotated[MoveAction | GripperAction, Field(discriminator="action")]
ArmAction = Annotated[ArmMove | ArmGripper, Field(discriminator="action")]


@dataclass(frozen=True)
class ActionExecutionHooks:
    """Toolkit callbacks injected into :class:`ActionBatch` (breaks circular coupling)."""

    check_cancelled: Callable[[], None]
    record_action_state: Callable[..., ToolResult]
    public_state: Callable[[dict[str, Any] | None], dict[str, Any]]
    is_ended: Callable[[], bool]


def _compact_action_result(
    index: int, action: str, full: Mapping[str, Any]
) -> dict[str, Any]:
    """Keep only per-action incremental outcomes and errors; omit full robot state."""
    item: dict[str, Any] = {
        "index": index,
        "action": action,
        "status": full.get("status", "error"),
    }
    for key in (
        "arm",
        "reason",
        "error",
        "state_stale",
        "env_steps",
        "position_error_m",
        "rotation_error_rad",
        "opening_error",
        "displacement_initial_base_m",
        "yaw_change_rad",
        "mount_height_change_m",
        "translation_error_m",
        "height_error_m",
        "step",
    ):
        val = full.get(key)
        if val is not None:
            item[key] = val
    if "grasp_status" in full:
        item["grasp_status"] = full["grasp_status"]
    if ("grasp_status" in full or action == "set_gripper") and full.get(
        "opening"
    ) is not None:
        item["opening"] = full["opening"]
    return item


def _stop_reason(name: str, data: dict[str, Any]) -> str | None:
    """A contact-limited close may be followed by a lift in the same batch."""
    if data.get("terminated"):
        return "terminated"
    if data.get("truncated"):
        return "truncated"
    reason = data.get("reason")
    if data.get("status") == "error":
        return data.get("error") or reason or "error"
    if data.get("status") == "partial":
        if name == "set_gripper" and reason in {
            "blocked",
            "opening_differs",
            "binary_gripper",
        }:
            return None
        return reason or data.get("error") or "partial"
    return None


class ActionBatch:
    """Execute 1..K physical actions strictly in order."""

    argument_hint = (
        "Supply a non-empty actions list within K; each item must be "
        "move_to with a target or set_gripper with opening 0..1, and "
        "optional observe must be none, all, or a declared camera."
    )

    def __init__(
        self,
        adapter: RobotAdapter,
        store: ObservationStore,
        hooks: ActionExecutionHooks,
    ) -> None:
        self._adapter = adapter
        self._store = store
        self._hooks = hooks

    @tool
    def execute_actions(
        self,
        actions: Annotated[list[Action], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to/set_gripper actions strictly in list order. The entire list is validated before any movement. Each item finishes and is measured before the next begins. Stop immediately on native success, truncation, error, motion partial or gripper timeout; set_gripper contact partial (blocked/opening_differs/binary_gripper) is recorded and continues to the next item (e.g. lifting). Returns compact per-item outcomes, executed_count, zero-based stopped_at, stop_reason and final_state. Set observe to a camera name or "all" to capture RGB immediately after the batch without an extra view_env turn. Example: {"actions":[{"action":"move_to","xyz":[0.1,0,0.3]},{"action":"set_gripper","opening":0}],"observe":"wrist"}.

        Args:
            actions: Ordered list, at most the configured K; each item is move_to with xyz/orientation_rpy or set_gripper with opening. Omitted move targets keep the state measured at that item's start. The list contains only physical actions.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)

    def _execute_actions(
        self, actions: Sequence[BaseModel], *, observe: str = "none"
    ) -> ToolResult:
        robot = self._adapter
        store = self._store
        hooks = self._hooks
        results: list[dict[str, Any]] = []
        reason: str | None = None
        measured: dict[str, Any] | None = None
        for index, item in enumerate(actions):
            hooks.check_cancelled()
            if hooks.is_ended():
                reason = robot.ended_reason()
                break
            command = item.model_dump(exclude_none=True)
            name = command.pop("action")
            previous_step = store.latest_step
            begin = time.perf_counter()
            try:
                robot.refresh_coordinates()
                start_version = robot.frame_version
                native = getattr(robot, name)(**command)
                if native.execution_uncertain and robot.infrastructure_error is None:
                    robot.record_failure(
                        {
                            "action": name,
                            "message": "native outcome uncertain",
                            "execution_uncertain": True,
                        }
                    )
                outcome = hooks.record_action_state(
                    command={"action": name, **command},
                    result=native.to_dict(),
                    elapsed_s=time.perf_counter() - begin,
                    start_frame_version=start_version,
                ).data
            except ToolCancelled:
                raise
            except Exception as exc:
                logger.exception("Native action %s failed", name)
                detail = (
                    {**robot.infrastructure_error, "execution_uncertain": True}
                    if robot.infrastructure_error is not None
                    else {
                        "action": name,
                        "message": str(exc),
                        "execution_uncertain": True,
                    }
                )
                robot.record_failure(detail)
                outcome = {
                    "status": "error",
                    "error": "native action outcome is uncertain",
                    "step": store.latest_step,
                    "state_stale": True,
                }
            results.append(_compact_action_result(index, name, outcome))
            measured = (
                store.latest_snapshot.state
                if store.latest_step != previous_step
                else None
            )
            reason = _stop_reason(name, outcome)
            if reason is not None:
                break

        final_state = {"step": store.latest_step, **hooks.public_state(measured)}
        snapshot = store.latest_snapshot
        if final_state.get("truncated"):
            snapshot.truncated = True
        elif robot.infrastructure_error is None and (
            snapshot.terminated or snapshot.truncated
        ):
            final_state.update(
                terminated=snapshot.terminated, truncated=snapshot.truncated
            )
        data: dict[str, Any] = {
            "status": "completed" if reason is None else "stopped",
            "results": results,
            "executed_count": len(results),
            "stopped_at": len(results) - 1 if results else None,
            "stop_reason": reason,
            "final_state": final_state,
        }
        result = ToolResult(
            data=data, execution_uncertain=robot.infrastructure_error is not None
        )
        try:
            return self._with_observation(result, observe)
        except ToolCancelled:
            raise
        except Exception as exc:
            if results:
                detail = (
                    {**robot.infrastructure_error, "execution_uncertain": True}
                    if robot.infrastructure_error is not None
                    else {
                        "action": "execute_actions",
                        "message": str(exc),
                        "execution_uncertain": True,
                    }
                )
                robot.record_failure(detail)
            raise

    def _with_observation(self, result: ToolResult, camera: str) -> ToolResult:
        """Attach a batch's requested view only while the scene is still active."""
        robot = self._adapter
        store = self._store
        state = result.data.get("final_state", {})
        if (
            camera != "none"
            and robot.infrastructure_error is None
            and not self._hooks.is_ended()
            and not state.get("terminated")
            and not state.get("truncated")
        ):
            images, summaries = store.collect_views(camera)
            snapshot = store.latest_snapshot
            if snapshot.terminated or snapshot.truncated:
                state.update(
                    terminated=snapshot.terminated, truncated=snapshot.truncated
                )
                result.data.update(
                    status="stopped",
                    stop_reason="terminated" if snapshot.terminated else "truncated",
                )
            step = store.latest_step
            result.data["observation"] = {
                "step": step,
                "camera": camera,
                "images": summaries,
            }
            return ToolResult.from_images(
                result.data,
                view_image_pairs(images, summaries, step=step),
                execution_uncertain=result.execution_uncertain,
                recorded_step=step,
            )
        return result


class DualArmBatch(ActionBatch):
    argument_hint = (
        "Follow the declared native action fields and orientation "
        "convention; include the selected arm where required and use "
        "none, all, or a declared camera for observe."
    )

    @tool
    def execute_actions(
        self,
        actions: Annotated[list[ArmAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K actions strictly in order. Each move_to or set_gripper names one left or right arm. The other arm holds its last target. Read the compact per-item results and final_state; motion partial, gripper timeout, error, native success or truncation stops the remaining list, while set_gripper contact partial (blocked/opening_differs/binary_gripper) continues to the next item. Set observe to a camera name or "all" to capture RGB after the batch (default "none").

        Args:
            actions: Ordered list, at most the configured K; each item specifies arm ("left" or "right").
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)
