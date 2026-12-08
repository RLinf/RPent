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

"""Declarative evaluation spec and evaluator for ``components/tools/move_to``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from components.tools.move_to import (
    MoveOutcome,
    MoveRequest,
    MoveToSpec,
    PlannedMotionAdapter,
    ServoMotionAdapter,
    run_move_to,
)
from components.tools.move_to.orientation import (
    rotate_quat_z_wxyz,
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)
from rpent.evaluation.tool import (
    CaseResult,
    EpisodeSwitchFn,
    ReplayCaseRecord,
    ReplayEvalCase,
    ReplayToolEvaluator,
    ToolEvalSpec,
    parse_case_int,
)

if TYPE_CHECKING:
    import argparse

    from rpent.robots.robot_spec import RobotSpec


@dataclass(frozen=True)
class MoveToEvalCase(ReplayEvalCase):
    """One deterministic ``move_to`` replay evaluation case."""

    xyz: tuple[float, ...]
    arm: str | None = None
    target_yaw: float | None = None
    quat_wxyz: tuple[float, ...] | None = None
    gripper: float | str | None = None
    pos_tol_m: float | None = None
    rot_tol_rad: float | None = None
    step_clip_m: float | None = None
    yaw_step_clip_rad: float | None = None
    action_scale: float | None = None
    max_steps: int | None = None
    substeps: int | None = None


class MoveToEvaluator(ReplayToolEvaluator[MoveToEvalCase, MoveOutcome]):
    """Evaluate ``move_to`` reach success rate and error metrics directly on an env."""

    tool_name = "move_to"

    def __init__(
        self,
        *,
        spec: MoveToSpec,
        adapter: ServoMotionAdapter | PlannedMotionAdapter | None = None,
        env: Any = None,
        reset_fn: Callable[[], Any] | None = None,
        replay_fn: Callable[[Sequence[dict[str, Any]]], None] | None = None,
        switch_episode_fn: EpisodeSwitchFn | None = None,
        respawn_env_per_case: bool = False,
        robot_name: str | None = None,
    ) -> None:
        """Configure the evaluator with a ``MoveToSpec`` and environment hooks."""
        super().__init__(
            env=env,
            reset_fn=reset_fn,
            replay_fn=replay_fn,
            switch_episode_fn=switch_episode_fn,
            respawn_env_per_case=respawn_env_per_case,
            robot_name=robot_name,
        )
        self.spec = spec
        self.adapter = adapter

    def metadata(self) -> dict[str, Any]:
        """Record the active robot and ``MoveToSpec`` tolerances."""
        return {
            "robot": self.robot_name,
            "mode": self.spec.mode,
            "orientation_mode": self.spec.orientation_mode,
            "frame_id": self.spec.frame_id,
            "arms": list(self.spec.arms),
            "pos_tol_m": self.spec.pos_tol_m,
            "rot_tol_rad": self.spec.rot_tol_rad,
        }

    def on_episode_clear(self) -> None:
        """Drop any adapter referencing the closing episode environment."""
        self.adapter = None

    def on_env_ready(self, env: Any, case: MoveToEvalCase) -> None:
        """Bind a fresh motion adapter against the post-replay environment."""
        del case
        assert self.spec.bind_adapter is not None, (
            "MoveToSpec.bind_adapter is required to bind a live environment"
        )
        self.adapter = self.spec.bind_adapter(env=env)

    def current_eef_xyz(self, case: MoveToEvalCase) -> np.ndarray:
        """Read the active end-effector position from the bound motion adapter."""
        assert self.adapter is not None, "adapter must be bound before reading pose"
        if self.spec.mode == "servo":
            return np.asarray(
                cast(ServoMotionAdapter, self.adapter).get_position(),
                dtype=np.float64,
            )
        selected = case.arm or (self.spec.arms[0] if self.spec.arms else "")
        return np.asarray(
            cast(PlannedMotionAdapter, self.adapter).get_pose(selected).xyz,
            dtype=np.float64,
        )

    def _resolve_orientation(
        self, case: MoveToEvalCase
    ) -> tuple[list[float] | None, float | None]:
        """Return ``(quat_wxyz, target_yaw)`` for ``MoveRequest``."""
        assert self.adapter is not None, "adapter must be bound before running move_to"
        if case.quat_wxyz is not None:
            return list(case.quat_wxyz), None
        if case.target_yaw is None:
            return None, None
        if self.spec.mode == "planned":
            selected = case.arm or (self.spec.arms[0] if self.spec.arms else "")
            current_quat = (
                cast(PlannedMotionAdapter, self.adapter).get_pose(selected).quat_wxyz
            )
            if current_quat is None:
                raise ValueError(
                    f"adapter did not provide current orientation for arm {selected!r}"
                )
            base_yaw = yaw_from_quat_wxyz(to_wxyz(current_quat, "wxyz"))
            if base_yaw is None:
                raise ValueError(
                    f"cannot resolve absolute target_yaw for arm {selected!r} "
                    "near vertical singularity"
                )
            delta_yaw = wrap_angle_rad(case.target_yaw - base_yaw)
            return rotate_quat_z_wxyz(current_quat, delta_yaw).tolist(), None
        return None, case.target_yaw

    def run_case(self, case: MoveToEvalCase) -> MoveOutcome:
        """Execute ``run_move_to`` for a replay case."""
        assert self.adapter is not None, "adapter must be bound before running move_to"
        quat_wxyz, target_yaw = self._resolve_orientation(case)
        request = MoveRequest(
            xyz=list(case.xyz),
            arm=case.arm,
            quat_wxyz=quat_wxyz,
            target_yaw=target_yaw,
            gripper=case.gripper,
            pos_tol_m=case.pos_tol_m,
            rot_tol_rad=case.rot_tol_rad,
            step_clip_m=case.step_clip_m,
            yaw_step_clip_rad=case.yaw_step_clip_rad,
            action_scale=case.action_scale,
            max_steps=case.max_steps,
            substeps=case.substeps,
        )
        return run_move_to(self.spec, self.adapter, request)

    def judge_case(self, case: MoveToEvalCase, output: MoveOutcome) -> CaseResult:
        """Grade arrival and record tracking error metrics."""
        success = output.reached
        failure_reason = None if success else output.status
        metrics: dict[str, float | int | bool | None] = {
            "position_error_m": output.position_error_m,
            "orientation_error_rad": output.orientation_error_rad,
            "yaw_error_rad": (
                None if output.yaw_error_rad is None else abs(output.yaw_error_rad)
            ),
            "steps_used": output.steps_used,
            "waypoints": output.waypoints,
        }
        details: dict[str, Any] = {
            "status": output.status,
            "reached": output.reached,
            "target_xyz": output.target_xyz,
            "final_xyz": output.final_xyz,
            "position_error_m": output.position_error_m,
            "orientation_error_rad": output.orientation_error_rad,
            "yaw_error_rad": output.yaw_error_rad,
            "error": output.error,
        }
        return CaseResult(
            case_id=case.case_id,
            success=success,
            failure_reason=failure_reason,
            metrics=metrics,
            tags=dict(case.tags),
            details=details,
        )


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    """Return the first non-``None`` value matching any candidate key."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def parse_move_to_case(record: ReplayCaseRecord) -> MoveToEvalCase:
    """Parse one generic replay case record into a ``MoveToEvalCase``."""
    tool_args = record.tool_args
    raw_xyz = tool_args.get("xyz")
    xyz = tuple(float(v) for v in raw_xyz) if isinstance(raw_xyz, (list, tuple)) else ()
    raw_quat = _first_present(tool_args, "quat_wxyz", "quat")
    quat_wxyz = (
        tuple(float(v) for v in raw_quat)
        if isinstance(raw_quat, (list, tuple))
        else None
    )
    raw_yaw = tool_args.get("target_yaw")
    raw_pos_tol = _first_present(tool_args, "pos_tol_m", "tol")
    raw_rot_tol = _first_present(tool_args, "rot_tol_rad", "yaw_tol")
    raw_step_clip = _first_present(tool_args, "step_clip_m", "step_clip")
    raw_yaw_clip = _first_present(tool_args, "yaw_step_clip_rad", "yaw_step_clip")
    raw_action_scale = tool_args.get("action_scale")
    raw_max_steps = tool_args.get("max_steps")
    raw_substeps = tool_args.get("substeps")

    return MoveToEvalCase(
        case_id=record.case_id,
        xyz=xyz,
        arm=tool_args.get("arm"),
        target_yaw=None if raw_yaw is None else float(raw_yaw),
        quat_wxyz=quat_wxyz,
        gripper=tool_args.get("gripper"),
        pos_tol_m=None if raw_pos_tol is None else float(raw_pos_tol),
        rot_tol_rad=None if raw_rot_tol is None else float(raw_rot_tol),
        step_clip_m=None if raw_step_clip is None else float(raw_step_clip),
        yaw_step_clip_rad=None if raw_yaw_clip is None else float(raw_yaw_clip),
        action_scale=None if raw_action_scale is None else float(raw_action_scale),
        max_steps=(
            None
            if raw_max_steps is None
            else parse_case_int(raw_max_steps, "max_steps", case_id=record.case_id)
        ),
        substeps=(
            None
            if raw_substeps is None
            else parse_case_int(raw_substeps, "substeps", case_id=record.case_id)
        ),
        episode_id=record.episode_id,
        prefix_actions=record.prefix_actions,
        expected_before_xyz=record.expected_before_xyz,
        source=dict(record.source),
        tags=dict(record.tags),
    )


def _require_move_to_spec(robot_spec: RobotSpec) -> MoveToSpec:
    """Return the validated ``MoveToSpec`` declared by ``robot_spec``."""
    move_to_spec = robot_spec.tool_specs.get("move_to")
    if not isinstance(move_to_spec, MoveToSpec) or move_to_spec.bind_adapter is None:
        raise ValueError(
            f"robot {robot_spec.name!r} does not declare a move_to tool spec"
        )
    return move_to_spec


def _validate_robot(robot_spec: RobotSpec) -> None:
    """Verify that ``robot_spec`` exposes a runnable ``move_to`` tool spec."""
    _require_move_to_spec(robot_spec)


def _create_evaluator(
    robot_spec: RobotSpec,
    switch_episode: EpisodeSwitchFn,
    args: argparse.Namespace,
) -> MoveToEvaluator:
    """Bind ``ToolEvalRunner`` episode switches to a ``MoveToEvaluator``."""
    del args
    move_to_spec = _require_move_to_spec(robot_spec)
    respawn_env_per_case = (
        robot_spec.replay.respawn_env_per_case
        if robot_spec.replay is not None
        else False
    )
    return MoveToEvaluator(
        spec=move_to_spec,
        switch_episode_fn=switch_episode,
        respawn_env_per_case=respawn_env_per_case,
        robot_name=robot_spec.name,
    )


def get_eval_spec() -> ToolEvalSpec[MoveToEvalCase]:
    """Return the declarative evaluation spec for ``components/tools/move_to``."""
    return ToolEvalSpec(
        tool_name="move_to",
        description="Evaluate move_to against a flywheel trajectory replay bundle.",
        parse_case=parse_move_to_case,
        create_evaluator=_create_evaluator,
        validate_robot=_validate_robot,
    )
