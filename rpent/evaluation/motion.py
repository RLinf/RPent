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

"""Export recorded move_to cases and grade the robot's registered tool on replay."""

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
    from rpent.tools import ToolResult


@dataclass(frozen=True)
class MoveToReplay:
    """Locate the recorded and live end effector in world coordinates (metres)."""

    #: Return None when the arguments do not identify a single arm.
    read_xyz: Callable[[Any, str | None], Iterable[float] | None]
    #: Path in recorded observation data. The first three values are xyz.
    #: Dual-arm robots substitute the requested arm for ``{arm}``.
    observation_xyz_path: tuple[str, ...]


def _replay_for(robot: RobotSpec) -> MoveToReplay:
    replay = robot.replay.tools.get("move_to") if robot.replay else None
    if not isinstance(replay, MoveToReplay):
        raise ValueError(f"robot {robot.name!r} does not support move_to replay")
    return replay


def _normalize_receipt(data: dict[str, Any]) -> dict[str, Any]:
    """Use motion v2 field names for grading without changing the raw receipt."""
    if not data or data.get("action_contract") == "rpent.motion.v2":
        return data
    return {
        **data,
        "status": data.get("move_status"),
        "distance_m": data.get("final_dist_m", data.get("final_dist")),
        "steps": data.get("executed_steps", data.get("steps_used", data.get("steps"))),
        "rotation_error_rad": data.get("orientation_error_rad"),
        "yaw_error_rad": data.get("final_yaw_error_rad"),
    }


def _recorded_receipt(call: dict[str, Any]) -> dict[str, Any]:
    payload = (call.get("raw_result") or {}).get("data")
    data = payload.get("data") if isinstance(payload, dict) else None
    return _normalize_receipt(data) if isinstance(data, dict) else {}


def _live_receipt(result: ToolResult) -> dict[str, Any]:
    """Keep motion feedback and dispatch errors without copying the observation."""
    from rpent.tools import ToolValidationError

    data = result.data
    receipt = data.get("tool_result")
    if receipt is None:
        receipt = (data.get("log") or {}).get("result")
    if receipt is None:
        # Toolkit returns validation failures before it schedules a call.
        if isinstance(data.get("error"), str) and isinstance(data.get("errors"), list):
            raise ToolValidationError("move_to", data["errors"], message=data["error"])
        receipt = data

    raw = {
        key: value
        for key, value in receipt.items()
        if key not in ("images", "state", "artifacts", "log")
    }
    for key in (
        "action_contract",
        "code",
        "error",
        "state_capture_error",
        "stop_reason",
    ):
        if data.get(key) is not None:
            raw[key] = data[key]
    for flag in ("interrupted", "timed_out", "execution_uncertain"):
        if data.get(flag):
            raw[flag] = True
    if result.execution_uncertain:
        raw["execution_uncertain"] = True
    return raw


def _classify_receipt(
    data: dict[str, Any], *, failed: bool = False
) -> tuple[CaseBucket, str]:
    status = data.get("status")
    if (
        data.get("interrupted")
        or data.get("code") == "tool_cancelled"
        or data.get("stop_reason") == "cancelled"
    ):
        return "ignored", "call_cancelled"
    if status in ("plan_failed", "degenerate_orientation"):
        return "bad_case", status
    if (
        failed
        or data.get("error") is not None
        or data.get("timed_out")
        or data.get("execution_uncertain")
        or data.get("state_capture_error") is not None
    ):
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
    missing = ctx.call.get("missing", {}).get("before_observation_id", {})
    observations = [] if missing.get("reason") == "capture_failed" else [before]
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

    replay = _replay_for(ctx.robot_spec)
    arm = ctx.tool_args.get("arm")
    xyz = _recorded_xyz(ctx, replay.observation_xyz_path, arm)
    data = _recorded_receipt(ctx.call)
    source = {
        "orig_reached": data.get("reached"),
        "orig_final_dist_m": data.get("distance_m"),
        "orig_error": data.get("error"),
    }
    if "action_contract" in data:
        source["action_contract"] = data["action_contract"]
    return ReplayCaseExtras(
        expected={"before_xyz": xyz} if xyz is not None else {},
        tags={"arm": arm} if isinstance(arm, str) else {},
        source=source,
    )


class _MoveToEvaluator:
    tool_name = "move_to"

    def __init__(self, robot: RobotSpec, _args: argparse.Namespace) -> None:
        self.robot = robot.name
        self.replay = _replay_for(robot)

    def metadata(self) -> dict[str, Any]:
        return {"robot": self.robot}

    def evaluate_case(self, case: EvalCase, runtime: EvalRuntime) -> CaseResult:
        from rpent.evaluation import CaseResult, EvalInfrastructureError
        from rpent.utils.rpc import RpcError

        toolkit = runtime.toolkit
        if toolkit is None:
            raise EvalInfrastructureError("move_to evaluation requires a toolkit")
        tool = toolkit.get_tool(self.tool_name)
        if tool is None:
            raise EvalInfrastructureError(
                f"{self.robot} did not register {self.tool_name}"
            )

        source_contract = case.source.get("action_contract")
        target_contract = getattr(tool, "action_contract", None)
        if source_contract is not None and source_contract != target_contract:
            return CaseResult(
                case_id=case.case_id,
                success=False,
                failure_reason="action_contract_mismatch",
                tags=dict(case.tags),
                details={
                    "source_action_contract": source_contract,
                    "target_action_contract": target_contract,
                    "tool_args": case.tool_args,
                },
            )

        metrics: dict[str, float | int | bool | None] = {}
        if "before_xyz" in case.expected:
            try:
                actual = self.replay.read_xyz(runtime.env, case.tool_args.get("arm"))
            except RpcError as exc:
                raise EvalInfrastructureError(
                    f"failed to read the starting pose for {self.robot} "
                    f"case {case.case_id!r}: {exc}"
                ) from exc
            if actual is not None:
                metrics["replay_before_error_m"] = dist(
                    actual, case.expected["before_xyz"]
                )

        raw = _live_receipt(toolkit.execute_tool(self.tool_name, case.tool_args))
        data = _normalize_receipt(raw)
        bucket, reason = _classify_receipt(data)
        reached = bucket == "good_case"
        metrics.update(
            position_error_m=data.get("distance_m"),
            orientation_error_rad=data.get("rotation_error_rad"),
            steps_used=data.get("steps"),
            waypoints=data.get("waypoints"),
        )
        if data.get("yaw_error_rad") is not None:
            metrics["yaw_error_rad"] = abs(data["yaw_error_rad"])
        return CaseResult(
            case_id=case.case_id,
            success=reached,
            failure_reason=None if reached else reason,
            metrics=metrics,
            tags=dict(case.tags),
            details={**raw, "tool_args": case.tool_args},
        )


def get_move_to_eval_spec() -> ToolEvalSpec:
    """Return the CLI entry point for exporting and evaluating move_to cases."""
    from rpent.evaluation import ToolEvalSpec

    return ToolEvalSpec(
        tool_name="move_to",
        description="Replay recorded move_to calls and measure end-effector arrival.",
        create_evaluator=_MoveToEvaluator,
        runtime_components=("env",),
        classify_call=_classify_call,
        extract_extras=_case_extras,
        include_action_prefix=True,
        requires_toolkit=True,
    )
