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
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from components.tools.r1.toolkit import R1Toolkit
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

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
        description="Absolute grasp TCP xyz in the selected world frame, metres.",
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


class BaseMove(BaseModel):
    """Drive the chassis at a bounded local velocity, then stop."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_base"]
    vx: Annotated[float, Field(ge=-0.35, le=0.35, description="Forward speed in m/s.")]
    vy: Annotated[float, Field(ge=-0.35, le=0.35, description="Leftward speed in m/s.")]
    yaw_rate: Annotated[
        float, Field(ge=-0.5, le=0.5, description="Counterclockwise speed in rad/s.")
    ]
    duration_s: Annotated[float, Field(ge=0.1, le=2)]


class LiftMove(BaseModel):
    """Move only the arm mounting lift."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_lift"]
    delta_m: Annotated[
        float, Field(ge=-0.25, le=0.25, description="Relative lift height in metres.")
    ]
    duration_s: Annotated[float, Field(ge=0.1, le=5)] = 3


Action = Annotated[MoveAction | GripperAction, Field(discriminator="action")]
ArmAction = Annotated[ArmMove | ArmGripper, Field(discriminator="action")]
MobileAction = Annotated[
    MoveAction | GripperAction | BaseMove | LiftMove, Field(discriminator="action")
]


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
        "env_steps_consumed",
        "largest_residual",
        "ik_position_error_m",
        "ik_rotation_error_rad",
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
        item["opening"] = full["opening"]
    elif action == "set_gripper" and full.get("opening") is not None:
        item["opening"] = full["opening"]
    return item


_GRIPPER_NON_BLOCKING_PARTIAL_REASONS = frozenset(
    {
        "blocked",
        "opening_differs",
        "binary_gripper",
    }
)


class ActionBatch:
    """Execute 1..K physical actions strictly in order."""

    def __init__(self, toolkit: R1Toolkit | None):
        self.toolkit = toolkit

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
        tk = self.toolkit
        assert tk is not None
        results, reason, stopped_at = [], None, None
        tk.workflow_stats["batch_calls"] = tk.workflow_stats.get("batch_calls", 0) + 1
        for index, item in enumerate(actions):
            tk.raise_if_cancelled()
            if tk._primitives.ended:
                if tk.finalize_on_exit:
                    reason = (
                        "infrastructure_error"
                        if tk.infrastructure_error is not None
                        else ("truncated" if tk.truncated else "terminated")
                    )
                else:
                    reason = "terminated" if tk.solved() else "truncated"
                break
            command = item.model_dump(exclude_none=True)
            name = command.pop("action")
            begin = time.perf_counter()
            start_version = tk.frame_version()
            action_seq = int(tk.workflow_stats.get("atomic_actions", 0))
            perturber = getattr(tk._primitives, "_perturber", None)
            exec_command = dict(command)
            if (
                perturber is not None
                and perturber.config.enabled
                and name == "move_to"
                and exec_command.get("xyz") is not None
            ):
                residual = perturber.sample_tcp_residual(action_seq)
                exec_command["xyz"] = [
                    float(val) + float(delta)
                    for val, delta in zip(exec_command["xyz"], residual, strict=True)
                ]
            try:
                start_version = tk.frame_version(refresh=True)
                native = getattr(tk._primitives, name)(**exec_command)
                native_dict = native.to_dict()
                if (
                    perturber is not None
                    and perturber.config.enabled
                    and name == "set_gripper"
                    and native_dict.get("status") in {"ok", "reached"}
                    and float(command.get("opening", 1.0)) < 0.5
                    and perturber.should_inject_gripper_delay(action_seq)
                ):
                    native_dict = {
                        **native_dict,
                        "status": "partial",
                        "reason": "opening_differs",
                    }
                result = tk.get_env_state(
                    command={"action": name, **command},
                    result=native_dict,
                    elapsed_s=time.perf_counter() - begin,
                    start_frame_version=start_version,
                )
            except ToolCancelled:
                raise
            except Exception as exc:
                logger.exception("Native action %s failed", name)
                tk.action_error = {"action": name, "message": str(exc)}
                if tk.finalize_on_exit:
                    tk._primitives.infrastructure_error = tk.action_error
                tk._primitives._save_artifact(
                    "infrastructure_error.json", tk.action_error, None
                )
                result = ToolResult(
                    data={
                        "status": "error",
                        "error": "native action outcome is uncertain",
                        "step": tk._primitives.latest_step,
                        "state_stale": True,
                        "start_frame_version": start_version,
                    }
                )
            tk.workflow_stats["atomic_actions"] = (
                tk.workflow_stats.get("atomic_actions", 0) + 1
            )
            results.append(_compact_action_result(index, name, result.data))
            stopped_at = index
            if result.data.get("terminated") or result.data.get("truncated"):
                reason = "terminated" if result.data.get("terminated") else "truncated"
            elif result.data.get("status") == "error":
                reason = (
                    result.data.get("error") or result.data.get("reason") or "error"
                )
            elif result.data.get("status") == "partial":
                partial_reason = result.data.get("reason")
                if not (
                    name == "set_gripper"
                    and partial_reason in _GRIPPER_NON_BLOCKING_PARTIAL_REASONS
                ):
                    reason = partial_reason or result.data.get("error") or "partial"
            if reason is not None:
                break
        if results and tk.infrastructure_error is None and not tk._primitives.ended:
            after_batch = getattr(tk._primitives, "after_action_batch", None)
            if callable(after_batch):
                after_batch()
                if tk.infrastructure_error is not None:
                    reason = reason or "infrastructure_error"
                elif tk.solved():
                    reason = "terminated"
                elif tk._primitives.ended and reason is None:
                    reason = "truncated"
        if reason is not None:
            tk.workflow_stats["batch_pauses"] = (
                tk.workflow_stats.get("batch_pauses", 0) + 1
            )
        final_step = tk._primitives.latest_step
        final_state = (
            {"step": final_step, **tk._primitives.latest_snapshot.state}
            if tk.infrastructure_error is not None
            else {"step": final_step, **tk._robot_state()}
        )
        data: dict[str, Any] = {
            "status": "completed" if reason is None else "stopped",
            "results": results,
            "executed_count": len(results),
            "stopped_at": stopped_at,
            "stop_reason": reason,
            "final_state": final_state,
        }
        obs_images: list[bytes] = []
        if (
            observe != "none"
            and tk.infrastructure_error is None
            and not tk._primitives.ended
            and not final_state.get("terminated")
            and not final_state.get("truncated")
        ):
            obs_step = tk._primitives.latest_step
            obs_images, summaries = tk._collect_views(observe, obs_step)
            data["observation"] = {
                "step": obs_step,
                "camera": observe,
                "images": summaries,
            }
        return ToolResult(
            data=data,
            images=obs_images,
            execution_uncertain=tk.infrastructure_error is not None,
        )


class PositionMoveAction(BaseModel):
    """Translate the TCP with a fixed wrist orientation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_to"]
    xyz: Vector3 = Field(
        description="Absolute grasp TCP xyz in the selected world frame, metres."
    )
    orientation_rpy: None = Field(
        default=None,
        description="Fixed wrist orientation; omit or pass null.",
    )


PositionAction = Annotated[
    PositionMoveAction | GripperAction, Field(discriminator="action")
]


class PositionActionBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[PositionAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to/set_gripper actions strictly in list order. The entire list is validated before any movement. Each item finishes and is measured before the next begins. Stop immediately on native success, truncation, error, motion partial or gripper timeout; set_gripper contact partial (blocked/opening_differs/binary_gripper) is recorded and continues to the next item (e.g. lifting). Returns compact per-item outcomes, executed_count, zero-based stopped_at, stop_reason and final_state. Set observe to a camera name or "all" to capture RGB immediately after the batch, or use view_env without moving. Example: {"actions":[{"action":"move_to","xyz":[0.1,0,0.3]},{"action":"set_gripper","opening":0}],"observe":"gripperPOV"}.

        Args:
            actions: Ordered list, at most the configured K; each item is move_to with xyz only (fixed wrist orientation) or set_gripper with opening from 0 to 1. The list contains only physical actions.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)


class DualArmBatch(ActionBatch):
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


class MobileBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[MobileAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K ordered move_base, move_lift, move_to or set_gripper items. Each item controls one component. An arm target uses the selected coordinate convention at the start of its item. In general coordinates the mount follows the base and lift; supply the target for the frame after each preceding item. Motion partial, gripper timeout, error, success or truncation stops the remaining list, while set_gripper contact partial (blocked/opening_differs/binary_gripper) continues to the next item. Set observe to a camera name or "all" to capture RGB after the batch (default "none").

        Args:
            actions: Ordered list, at most the configured K.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)
