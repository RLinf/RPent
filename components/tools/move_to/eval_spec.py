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

"""Export recorded move_to cases and grade each robot's native tool on replay."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import dist
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import argparse

    from rpent.evaluation import (
        CaseBucket,
        CaseResult,
        EvalCase,
        EvalRuntime,
        ReplayCaseContext,
        ReplayCaseExtras,
        ToolEvalSpec,
    )
    from rpent.robots import RobotSpec
    from rpent.tools import Tool


@dataclass(frozen=True)
class MoveToReplay:
    """Bind the native tool after prefix replay and locate its EEF in world metres."""

    bind: Callable[[EvalRuntime], Tool]
    read_xyz: Callable[[Any, str | None], Iterable[float]]
    #: Path in recorded observation data. The first three values are xyz.
    #: Dual-arm robots substitute the requested arm for ``{arm}``.
    observation_xyz_path: tuple[str, ...]


def _binding_for(robot: RobotSpec) -> MoveToReplay:
    binding = robot.replay.tools.get("move_to") if robot.replay else None
    if not isinstance(binding, MoveToReplay):
        raise ValueError(f"robot {robot.name!r} does not support move_to replay")
    return binding


def _recorded_receipt(call: dict[str, Any]) -> dict[str, Any]:
    payload = (call.get("raw_result") or {}).get("data")
    data = payload.get("data") if isinstance(payload, dict) else None
    return data if isinstance(data, dict) else {}


def _classify_receipt(
    data: dict[str, Any], *, failed: bool = False
) -> tuple[CaseBucket, str]:
    status = data.get("move_status")
    if data.get("interrupted") or data.get("stop_reason") == "cancelled":
        return "ignored", "call_cancelled"
    if status in ("plan_failed", "degenerate_orientation"):
        return "bad_case", status
    if failed or data.get("error") is not None:
        return "bad_case", "call_failed"
    if status == "not_reached":
        return "bad_case", status
    if status == "episode_ended":
        return "ignored", status
    if status == "reached" and data.get("reached") is True:
        return "good_case", status
    return (
        "ignored",
        "missing_move_status" if status is None else f"unexpected_move_status:{status}",
    )


def _classify_call(call: dict[str, Any]) -> tuple[CaseBucket, str]:
    status = call.get("status")
    if status in ("cancelled", "not_executed", "requested", "running"):
        return "ignored", f"call_{status}"
    data = _recorded_receipt(call)
    if not data and status != "failed":
        return "ignored", "missing_raw_result"
    return _classify_receipt(data, failed=status == "failed")


def _recorded_xyz(
    ctx: ReplayCaseContext, path: tuple[str, ...], arm: str | None
) -> list[float] | None:
    from rpent.session.trajectory_reader import decode_recorded_value

    call_id = ctx.call["tool_call_id"]
    before = next(
        (
            action.get("before_observation")
            for action in ctx.actions
            if action.get("tool_call_id") == call_id
        ),
        None,
    )
    observations = [before]
    if ctx.prefix_len:
        last = ctx.prefix_start + ctx.prefix_len - 1
        observations.append(ctx.actions[last].get("after_observation"))
    for observation in observations:
        value = ((observation or {}).get("payload") or {}).get("data")
        for key in path:
            value = value.get(key.format(arm=arm)) if isinstance(value, dict) else None
        pose = decode_recorded_value(ctx.trajectory_root, value)
        if isinstance(pose, list) and len(pose) >= 3:
            return pose[:3]
    return None


def _case_extras(ctx: ReplayCaseContext) -> ReplayCaseExtras:
    from rpent.evaluation import ReplayCaseExtras

    binding = _binding_for(ctx.robot_spec)
    arm = ctx.tool_args.get("arm")
    xyz = _recorded_xyz(ctx, binding.observation_xyz_path, arm)
    data = _recorded_receipt(ctx.call)
    return ReplayCaseExtras(
        expected={"before_xyz": xyz} if xyz is not None else {},
        tags={"arm": arm} if isinstance(arm, str) else {},
        source={
            "orig_reached": data.get("reached"),
            "orig_final_dist_m": data.get("final_dist_m", data.get("final_dist")),
            "orig_error": data.get("error"),
        },
    )


def _export_cases(args: argparse.Namespace) -> dict[str, Any]:
    from rpent.evaluation import export_replay_cases

    return export_replay_cases(
        args.inputs,
        args.output,
        tool_name="move_to",
        classify_call=_classify_call,
        extract_extras=_case_extras,
        pattern=args.pattern,
        robot=args.robot,
        good_sample=args.good_sample,
        seed=args.seed,
    )


class _MoveToEvaluator:
    tool_name = "move_to"

    def __init__(self, robot: RobotSpec, _args: argparse.Namespace) -> None:
        self.robot = robot.name
        self.binding = _binding_for(robot)

    def metadata(self) -> dict[str, Any]:
        return {"robot": self.robot}

    def evaluate_case(self, case: EvalCase, runtime: EvalRuntime) -> CaseResult:
        from rpent.evaluation import CaseResult

        tool = self.binding.bind(runtime)
        args = tool.args_schema.model_validate(case.tool_args, strict=True).model_dump()
        metrics: dict[str, float | int | bool | None] = {}
        if "before_xyz" in case.expected:
            actual = self.binding.read_xyz(runtime.env, args.get("arm"))
            metrics["replay_before_error_m"] = dist(actual, case.expected["before_xyz"])

        data = tool(**args).to_dict()
        bucket, reason = _classify_receipt(data)
        reached = bucket == "good_case"
        metrics.update(
            position_error_m=data.get("final_dist_m", data.get("final_dist")),
            orientation_error_rad=data.get("orientation_error_rad"),
            steps_used=data.get(
                "executed_steps", data.get("steps_used", data.get("steps"))
            ),
            waypoints=data.get("waypoints"),
        )
        if "final_yaw_error_rad" in data:
            metrics["yaw_error_rad"] = abs(data["final_yaw_error_rad"])
        return CaseResult(
            case_id=case.case_id,
            success=reached,
            failure_reason=None if reached else reason,
            metrics=metrics,
            tags=dict(case.tags),
            details={**data, "tool_args": case.tool_args},
        )


def get_eval_spec() -> ToolEvalSpec:
    """Return the CLI entry point for exporting and evaluating move_to cases."""
    from rpent.evaluation import ToolEvalSpec, add_replay_export_args

    return ToolEvalSpec(
        tool_name="move_to",
        description="Replay recorded move_to calls and measure end-effector arrival.",
        create_evaluator=_MoveToEvaluator,
        runtime_components=("env",),
        add_export_args=add_replay_export_args,
        export_cases=_export_cases,
    )
