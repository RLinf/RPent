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

"""Direct tool-level evaluation for ``components/tools/move_to``."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from components.tools.evaluation import CaseResult, EvalCase, ToolEvaluator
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


@dataclass(frozen=True)
class MoveToEvalCase(EvalCase):
    """One deterministic ``move_to`` evaluation case."""

    xyz: tuple[float, float, float]
    relative: bool = True
    arm: str | None = None
    target_yaw: float | None = None
    relative_yaw: bool = True
    quat_wxyz: tuple[float, float, float, float] | None = None
    expect_reached: bool = True


class MoveToEvaluator(ToolEvaluator[MoveToEvalCase, MoveOutcome]):
    """Evaluate ``move_to`` reach success rate and error metrics directly on an env."""

    tool_name = "move_to"

    def __init__(
        self,
        *,
        spec: MoveToSpec,
        adapter: ServoMotionAdapter | PlannedMotionAdapter,
        reset_fn: Callable[[], Any] | None = None,
        robot_name: str | None = None,
    ) -> None:
        self.spec = spec
        self.adapter = adapter
        self._reset_fn = reset_fn
        self.robot_name = robot_name

    def metadata(self) -> dict[str, Any]:
        """Record the active robot and ``MoveToSpec`` tolerances."""
        return {
            "robot": self.robot_name,
            "mode": self.spec.mode,
            "frame_id": self.spec.frame_id,
            "arms": list(self.spec.arms),
            "pos_tol_m": self.spec.pos_tol_m,
            "rot_tol_rad": self.spec.rot_tol_rad,
        }

    def setup_case(self, case: MoveToEvalCase) -> None:
        """Reset the environment before each case when ``reset_fn`` is provided."""
        del case
        if self._reset_fn is not None:
            self._reset_fn()

    def _current_xyz(self, arm: str | None) -> np.ndarray:
        if self.spec.mode == "servo":
            return np.asarray(
                cast(ServoMotionAdapter, self.adapter).get_position(),
                dtype=np.float64,
            )
        selected = arm or (self.spec.arms[0] if self.spec.arms else "")
        return np.asarray(
            cast(PlannedMotionAdapter, self.adapter).get_pose(selected).xyz,
            dtype=np.float64,
        )

    def _resolve_orientation(
        self, case: MoveToEvalCase
    ) -> tuple[list[float] | None, float | None]:
        """Return ``(quat_wxyz, target_yaw)`` for ``MoveRequest``."""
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
            return rotate_quat_z_wxyz(current_quat, case.target_yaw).tolist(), None
        if not case.relative_yaw:
            return None, case.target_yaw
        raw_quat = cast(ServoMotionAdapter, self.adapter).get_orientation()
        base_yaw = yaw_from_quat_wxyz(to_wxyz(raw_quat, self.spec.quat_order))
        if base_yaw is None:
            return None, case.target_yaw
        return None, wrap_angle_rad(base_yaw + case.target_yaw)

    def run_case(self, case: MoveToEvalCase) -> MoveOutcome:
        """Resolve relative offsets and execute ``run_move_to``."""
        if case.relative:
            target_xyz = (
                self._current_xyz(case.arm) + np.asarray(case.xyz, dtype=np.float64)
            ).tolist()
        else:
            target_xyz = list(case.xyz)
        quat_wxyz, target_yaw = self._resolve_orientation(case)
        request = MoveRequest(
            xyz=target_xyz,
            arm=case.arm,
            quat_wxyz=quat_wxyz,
            target_yaw=target_yaw,
        )
        return run_move_to(self.spec, self.adapter, request)

    def judge_case(self, case: MoveToEvalCase, output: MoveOutcome) -> CaseResult:
        """Grade arrival against ``case.expect_reached`` and record error metrics."""
        if case.expect_reached:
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
        else:
            success = not output.reached
            failure_reason = None if success else "unexpected_reached"
            # Omit out-of-workspace distances from tracking-error aggregates.
            metrics = {
                "steps_used": output.steps_used,
                "waypoints": output.waypoints,
            }
        return CaseResult(
            case_id=case.case_id,
            success=success,
            failure_reason=failure_reason,
            metrics=metrics,
            tags=dict(case.tags),
            details={
                "status": output.status,
                "reached": output.reached,
                "expect_reached": case.expect_reached,
                "target_xyz": output.target_xyz,
                "final_xyz": output.final_xyz,
                "position_error_m": output.position_error_m,
                "orientation_error_rad": output.orientation_error_rad,
                "yaw_error_rad": output.yaw_error_rad,
                "error": output.error,
            },
        )


def default_move_to_cases(
    spec: MoveToSpec,
    *,
    include_unreachable: bool = False,
) -> list[MoveToEvalCase]:
    """Build a robot-agnostic relative-offset benchmark suite for ``spec``."""
    arms: Sequence[str | None] = spec.arms if spec.arms else (None,)
    offsets: tuple[tuple[str, tuple[float, float, float], str], ...] = (
        ("short_pos_x", (0.05, 0.0, 0.0), "short"),
        ("short_neg_x", (-0.05, 0.0, 0.0), "short"),
        ("short_pos_y", (0.0, 0.05, 0.0), "short"),
        ("short_neg_y", (0.0, -0.05, 0.0), "short"),
        ("short_pos_z", (0.0, 0.0, 0.05), "short"),
        ("short_neg_z", (0.0, 0.0, -0.05), "short"),
        ("medium_diag_a", (0.08, 0.08, 0.04), "medium"),
        ("medium_diag_b", (-0.08, -0.08, 0.04), "medium"),
        ("long_diag", (0.14, -0.12, 0.06), "long"),
    )
    cases: list[MoveToEvalCase] = []
    for arm in arms:
        prefix = f"{arm}_" if arm is not None else ""
        base_tags = {"arm": arm} if arm is not None else {}
        for name, delta, bucket in offsets:
            cases.append(
                MoveToEvalCase(
                    case_id=f"{prefix}{name}",
                    xyz=delta,
                    relative=True,
                    arm=arm,
                    tags={**base_tags, "distance": bucket, "kind": "reachable"},
                )
            )
        if spec.orientation_mode in {"yaw", "quat"}:
            for label, delta, dyaw in (
                ("yaw_pos", (0.05, 0.0, 0.0), 0.4),
                ("yaw_neg", (0.0, 0.05, 0.0), -0.4),
            ):
                cases.append(
                    MoveToEvalCase(
                        case_id=f"{prefix}{label}",
                        xyz=delta,
                        relative=True,
                        arm=arm,
                        target_yaw=dyaw,
                        relative_yaw=True,
                        tags={**base_tags, "distance": "short", "kind": "pose"},
                    )
                )
        if include_unreachable:
            cases.append(
                MoveToEvalCase(
                    case_id=f"{prefix}unreachable_far",
                    xyz=(5.0, 5.0, 5.0),
                    relative=False,
                    arm=arm,
                    expect_reached=False,
                    tags={**base_tags, "kind": "unreachable"},
                )
            )
    return cases


def load_cases_json(path: Path | str) -> list[MoveToEvalCase]:
    """Load custom ``MoveToEvalCase`` entries from a JSON array file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(
            f"cases file must contain a JSON array, got {type(raw).__name__}"
        )
    cases: list[MoveToEvalCase] = []
    for item in raw:
        quat = item.get("quat_wxyz")
        cases.append(
            MoveToEvalCase(
                case_id=str(item["case_id"]),
                xyz=tuple(float(v) for v in item["xyz"]),  # type: ignore[arg-type]
                relative=bool(item.get("relative", True)),
                arm=item.get("arm"),
                target_yaw=item.get("target_yaw"),
                relative_yaw=bool(item.get("relative_yaw", True)),
                quat_wxyz=(
                    None if quat is None else tuple(float(v) for v in quat)  # type: ignore[arg-type]
                ),
                expect_reached=bool(item.get("expect_reached", True)),
                tags=dict(item.get("tags") or {}),
            )
        )
    return cases


def main(argv: Sequence[str] | None = None) -> int:
    """Spawn or connect to a robot's ``env`` service and evaluate ``move_to``."""
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.robots import get_robot_spec, get_tool_specs

    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--robot", default=None)
    known, _ = probe.parse_known_args(argv)

    parser = argparse.ArgumentParser(
        prog="python -m components.tools.move_to.eval",
        description="Evaluate move_to directly against a robot environment.",
    )
    parser.add_argument(
        "--robot", required=True, help="Robot name (e.g. libero, robotwin)."
    )
    parser.add_argument("--output", type=Path, default=None, help="Report JSON path.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="Optional JSON file of MoveToEvalCase entries.",
    )
    parser.add_argument(
        "--include-unreachable",
        action="store_true",
        help="Include out-of-workspace negative cases in the default suite.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable live progress output on stderr.",
    )
    if known.robot is None:
        parser.parse_args(argv)
        return 2

    robot_spec = get_robot_spec(known.robot)
    move_to_spec = get_tool_specs(known.robot).get("move_to")
    if not isinstance(move_to_spec, MoveToSpec) or move_to_spec.bind_adapter is None:
        raise ValueError(f"robot {known.robot!r} does not declare a move_to tool spec")

    robot_spec.add_cli_args(parser, False)
    args = parser.parse_args(argv)

    cases = (
        load_cases_json(args.cases)
        if args.cases is not None
        else default_move_to_cases(
            move_to_spec, include_unreachable=args.include_unreachable
        )
    )
    if args.output is not None:
        log_dir = args.output.parent
        log_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"move_to_eval_{known.robot}_")
        log_dir = Path(temp_ctx.name)

    daemons: list[Any] = []
    show_progress = not args.no_progress
    try:
        if show_progress:
            sys.stderr.write(f"[move_to] starting {known.robot} env...\n")
            sys.stderr.flush()
        env_started = time.perf_counter()
        daemons, runtime_kwargs = robot_spec.init_runtime(
            args,
            log_dir,
            NullDashboardEventSink(),
            {"env"},
        )
        if show_progress:
            sys.stderr.write(
                f"[move_to] env ready ({time.perf_counter() - env_started:.1f}s)\n"
            )
            sys.stderr.flush()
        env = runtime_kwargs["env"]
        adapter = move_to_spec.bind_adapter(env=env)
        evaluator = MoveToEvaluator(
            spec=move_to_spec,
            adapter=adapter,
            reset_fn=env.reset,
            robot_name=known.robot,
        )
        report = evaluator.evaluate(
            cases, output_path=args.output, progress=show_progress
        )
        summary = {
            "tool": report.tool_name,
            "robot": known.robot,
            "total": report.total,
            "succeeded": report.succeeded,
            "failed": report.failed,
            "success_rate": round(report.success_rate, 4),
            "failure_breakdown": report.failure_breakdown,
            "metrics_summary": report.metrics_summary,
            "by_tag": report.by_tag,
        }
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        for daemon in reversed(daemons):
            daemon.stop()
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
