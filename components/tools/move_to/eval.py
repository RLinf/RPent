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
from dataclasses import dataclass, field
from functools import partial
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

    xyz: tuple[float, ...]
    relative: bool = True
    arm: str | None = None
    target_yaw: float | None = None
    relative_yaw: bool = True
    quat_wxyz: tuple[float, ...] | None = None
    expect_reached: bool = True
    gripper: float | str | None = None
    pos_tol_m: float | None = None
    rot_tol_rad: float | None = None
    step_clip_m: float | None = None
    yaw_step_clip_rad: float | None = None
    action_scale: float | None = None
    max_steps: int | None = None
    substeps: int | None = None
    episode_id: str | None = None
    prefix_actions: tuple[dict[str, Any], ...] = ()
    expected_before_xyz: tuple[float, float, float] | None = None
    source: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplayBundle:
    """Loaded trajectory replay dataset exported by ``flywheel.move_to_cases``."""

    robot: str
    episodes: dict[str, dict[str, Any]]
    cases: list[MoveToEvalCase]


AdapterFactory = Callable[[], ServoMotionAdapter | PlannedMotionAdapter]
EpisodeSwitchFn = Callable[
    [str],
    tuple[
        ServoMotionAdapter | PlannedMotionAdapter | AdapterFactory,
        Callable[[], Any],
        Callable[[Sequence[dict[str, Any]]], None] | None,
    ],
]


class MoveToEvaluator(ToolEvaluator[MoveToEvalCase, MoveOutcome]):
    """Evaluate ``move_to`` reach success rate and error metrics directly on an env."""

    tool_name = "move_to"

    def __init__(
        self,
        *,
        spec: MoveToSpec,
        adapter: ServoMotionAdapter | PlannedMotionAdapter | None = None,
        adapter_factory: AdapterFactory | None = None,
        reset_fn: Callable[[], Any] | None = None,
        replay_fn: Callable[[Sequence[dict[str, Any]]], None] | None = None,
        switch_episode_fn: EpisodeSwitchFn | None = None,
        robot_name: str | None = None,
    ) -> None:
        self.spec = spec
        self.adapter = adapter
        self._adapter_factory = adapter_factory
        self._reset_fn = reset_fn
        self._replay_fn = replay_fn
        self._switch_episode_fn = switch_episode_fn
        self._active_episode_id: str | None = None
        self._last_replay_error_m: float | None = None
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
        """Reset the environment and replay any recorded prefix actions before ``case``."""
        self._last_replay_error_m = None
        if (
            self._switch_episode_fn is not None
            and case.episode_id is not None
            and case.episode_id != self._active_episode_id
        ):
            self.adapter = None
            self._adapter_factory = None
            self._reset_fn = None
            self._replay_fn = None
            self._active_episode_id = None
            bound, self._reset_fn, self._replay_fn = self._switch_episode_fn(
                case.episode_id
            )
            if callable(bound):
                self._adapter_factory = bound
            else:
                self.adapter = bound
            self._active_episode_id = case.episode_id
        if self._reset_fn is not None:
            self._reset_fn()
        if case.prefix_actions:
            if self._replay_fn is None:
                raise RuntimeError("replay_fn is required to replay prefix actions")
            self._replay_fn(case.prefix_actions)
        if self._adapter_factory is not None:
            self.adapter = self._adapter_factory()
        if case.expected_before_xyz is not None:
            actual = self._current_xyz(case.arm)
            expected = np.asarray(case.expected_before_xyz, dtype=np.float64)
            self._last_replay_error_m = float(np.linalg.norm(actual - expected))

    def _current_xyz(self, arm: str | None) -> np.ndarray:
        assert self.adapter is not None, "adapter must be bound before reading pose"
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
        assert self.adapter is not None, "adapter must be bound before running move_to"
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
        if self._last_replay_error_m is not None:
            metrics["replay_before_error_m"] = self._last_replay_error_m
        details: dict[str, Any] = {
            "status": output.status,
            "reached": output.reached,
            "expect_reached": case.expect_reached,
            "target_xyz": output.target_xyz,
            "final_xyz": output.final_xyz,
            "position_error_m": output.position_error_m,
            "orientation_error_rad": output.orientation_error_rad,
            "yaw_error_rad": output.yaw_error_rad,
            "error": output.error,
        }
        if self._last_replay_error_m is not None:
            details["replay_before_error_m"] = self._last_replay_error_m
        if case.source:
            details["source"] = dict(case.source)
        return CaseResult(
            case_id=case.case_id,
            success=success,
            failure_reason=failure_reason,
            metrics=metrics,
            tags=dict(case.tags),
            details=details,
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


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _parse_replay_bundle(raw: dict[str, Any]) -> ReplayBundle:
    if raw.get("tool_name") != "move_to":
        raise ValueError(
            f"replay bundle tool_name must be 'move_to', got {raw.get('tool_name')!r}"
        )
    robot = raw.get("robot")
    if not isinstance(robot, str) or not robot:
        raise ValueError(f"replay bundle missing valid robot name, got {robot!r}")
    episodes = raw.get("episodes")
    if not isinstance(episodes, dict):
        raise ValueError("replay bundle 'episodes' must be a JSON object")
    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("replay bundle 'cases' must be a JSON array")

    cases: list[MoveToEvalCase] = []
    for item in raw_cases:
        episode_id = str(item["episode_id"])
        episode = episodes.get(episode_id)
        if not isinstance(episode, dict):
            raise ValueError(
                f"case {item.get('case_id')!r} references missing episode {episode_id!r}"
            )
        ep_actions = episode.get("actions") or []
        prefix_start = int(item.get("prefix_start", 0))
        prefix_len = int(item.get("prefix_len", 0))
        if (
            prefix_start < 0
            or prefix_len < 0
            or prefix_start + prefix_len > len(ep_actions)
        ):
            raise ValueError(
                f"case {item.get('case_id')!r} prefix slice [{prefix_start}:{prefix_start + prefix_len}] "
                f"out of bounds for episode {episode_id!r} ({len(ep_actions)} actions)"
            )
        tool_args = item.get("tool_args")
        if not isinstance(tool_args, dict):
            tool_args = {}

        raw_xyz = tool_args.get("xyz")
        xyz = (
            tuple(float(v) for v in raw_xyz)
            if isinstance(raw_xyz, (list, tuple))
            else ()
        )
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
        raw_before = item.get("expected_before_xyz")
        expected_before_xyz = (
            (float(raw_before[0]), float(raw_before[1]), float(raw_before[2]))
            if isinstance(raw_before, (list, tuple)) and len(raw_before) >= 3
            else None
        )

        cases.append(
            MoveToEvalCase(
                case_id=str(item["case_id"]),
                xyz=xyz,
                relative=False,
                arm=tool_args.get("arm"),
                target_yaw=None if raw_yaw is None else float(raw_yaw),
                relative_yaw=False,
                quat_wxyz=quat_wxyz,
                expect_reached=True,
                gripper=tool_args.get("gripper"),
                pos_tol_m=None if raw_pos_tol is None else float(raw_pos_tol),
                rot_tol_rad=None if raw_rot_tol is None else float(raw_rot_tol),
                step_clip_m=None if raw_step_clip is None else float(raw_step_clip),
                yaw_step_clip_rad=None if raw_yaw_clip is None else float(raw_yaw_clip),
                action_scale=(
                    None if raw_action_scale is None else float(raw_action_scale)
                ),
                max_steps=None if raw_max_steps is None else int(raw_max_steps),
                substeps=None if raw_substeps is None else int(raw_substeps),
                episode_id=episode_id,
                prefix_actions=tuple(
                    ep_actions[prefix_start : prefix_start + prefix_len]
                ),
                expected_before_xyz=expected_before_xyz,
                source=dict(item.get("source") or {}),
                tags=dict(item.get("tags") or {}),
            )
        )
    return ReplayBundle(robot=robot, episodes=episodes, cases=cases)


def load_replay_bundle(path: Path | str) -> ReplayBundle:
    """Load a trajectory replay bundle exported by ``flywheel.move_to_cases``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            f"replay bundle file must contain a JSON object, got {type(raw).__name__}"
        )
    return _parse_replay_bundle(raw)


def _overlay_env_config(
    base_args: argparse.Namespace, env_config: dict[str, Any]
) -> argparse.Namespace:
    ep_args = argparse.Namespace(**vars(base_args))
    for key, value in env_config.items():
        if key in {"robot_name", "cuda_device"} or key.endswith(
            ("_cuda_device", "_endpoint")
        ):
            continue
        setattr(ep_args, key, value)
    return ep_args


def main(argv: Sequence[str] | None = None) -> int:
    """Spawn or connect to a robot's ``env`` service and evaluate ``move_to``."""
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.robots import get_robot_spec, get_tool_specs

    argv_list = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--robot", default=None)
    probe.add_argument("--cases", type=Path, default=None)
    known, _ = probe.parse_known_args(argv_list)

    bundle: ReplayBundle | None = None
    custom_cases: list[MoveToEvalCase] | None = None
    if known.cases is not None:
        if known.cases.is_file():
            raw_cases_doc = json.loads(known.cases.read_text(encoding="utf-8"))
            if isinstance(raw_cases_doc, dict):
                bundle = _parse_replay_bundle(raw_cases_doc)
            else:
                custom_cases = load_cases_json(known.cases)
        elif "-h" not in argv_list and "--help" not in argv_list:
            raise FileNotFoundError(f"cases file not found: {known.cases}")

    if bundle is not None and known.robot is not None and known.robot != bundle.robot:
        raise ValueError(
            f"--robot {known.robot!r} does not match replay bundle robot {bundle.robot!r}"
        )
    robot_name = known.robot or (bundle.robot if bundle is not None else None)

    parser = argparse.ArgumentParser(
        prog="python -m components.tools.move_to.eval",
        description="Evaluate move_to directly against a robot environment.",
    )
    parser.add_argument(
        "--robot",
        required=bundle is None,
        default=bundle.robot if bundle is not None else None,
        help="Robot name (e.g. libero, robotwin). Inferred automatically for replay bundles.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Report JSON path.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help=(
            "Optional JSON file: either a MoveToEvalCase array or a replay bundle "
            "exported by components.tools.flywheel.move_to_cases."
        ),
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
    if robot_name is None:
        parser.parse_args(argv_list)
        return 2

    robot_spec = get_robot_spec(robot_name)
    move_to_spec = get_tool_specs(robot_name).get("move_to")
    if not isinstance(move_to_spec, MoveToSpec) or move_to_spec.bind_adapter is None:
        raise ValueError(f"robot {robot_name!r} does not declare a move_to tool spec")

    robot_spec.add_cli_args(parser, bundle is not None)
    args = parser.parse_args(argv_list)

    if bundle is not None:
        if (
            any(case.prefix_actions for case in bundle.cases)
            and move_to_spec.replay_actions is None
        ):
            raise ValueError(
                f"robot {robot_name!r} move_to spec does not declare replay_actions"
            )
        cases = bundle.cases
    elif custom_cases is not None:
        cases = custom_cases
    else:
        cases = default_move_to_cases(
            move_to_spec, include_unreachable=args.include_unreachable
        )

    if args.output is not None:
        log_dir = args.output.parent
        log_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"move_to_eval_{robot_name}_")
        log_dir = Path(temp_ctx.name)

    daemons: list[Any] = []
    show_progress = not args.no_progress

    def _stop_daemons() -> None:
        while daemons:
            daemon = daemons.pop()
            try:
                daemon.stop()
            except Exception:
                pass

    try:
        if bundle is not None:

            def _switch_episode(episode_id: str):
                _stop_daemons()
                episode = bundle.episodes[episode_id]
                ep_args = _overlay_env_config(args, episode.get("env_config") or {})
                ep_tag = str(episode.get("recipe_tag") or episode_id[:12])
                safe_name = f"{ep_tag}_{episode_id[:8]}".replace("/", "_")
                ep_log_dir = log_dir / "episodes" / safe_name
                ep_log_dir.mkdir(parents=True, exist_ok=True)
                if show_progress:
                    prefix = "\n" if sys.stderr.isatty() else ""
                    sys.stderr.write(
                        f"{prefix}[move_to] starting {robot_name} env ({ep_tag})...\n"
                    )
                    sys.stderr.flush()
                env_started = time.perf_counter()
                ep_daemons, runtime_kwargs = robot_spec.init_runtime(
                    ep_args,
                    ep_log_dir,
                    NullDashboardEventSink(),
                    {"env"},
                )
                daemons.extend(ep_daemons)
                if show_progress:
                    sys.stderr.write(
                        f"[move_to] env ready ({ep_tag}, {time.perf_counter() - env_started:.1f}s)\n"
                    )
                    sys.stderr.flush()
                env = runtime_kwargs.get("env") or runtime_kwargs["env_client"]
                adapter_factory = partial(move_to_spec.bind_adapter, env=env)
                replay_fn = (
                    partial(move_to_spec.replay_actions, env)
                    if move_to_spec.replay_actions is not None
                    else None
                )
                return adapter_factory, env.reset, replay_fn

            evaluator = MoveToEvaluator(
                spec=move_to_spec,
                switch_episode_fn=_switch_episode,
                robot_name=robot_name,
            )
        else:
            if show_progress:
                sys.stderr.write(f"[move_to] starting {robot_name} env...\n")
                sys.stderr.flush()
            env_started = time.perf_counter()
            ep_daemons, runtime_kwargs = robot_spec.init_runtime(
                args,
                log_dir,
                NullDashboardEventSink(),
                {"env"},
            )
            daemons.extend(ep_daemons)
            if show_progress:
                sys.stderr.write(
                    f"[move_to] env ready ({time.perf_counter() - env_started:.1f}s)\n"
                )
                sys.stderr.flush()
            env = runtime_kwargs.get("env") or runtime_kwargs["env_client"]
            evaluator = MoveToEvaluator(
                spec=move_to_spec,
                adapter_factory=partial(move_to_spec.bind_adapter, env=env),
                reset_fn=env.reset,
                robot_name=robot_name,
            )
        report = evaluator.evaluate(
            cases, output_path=args.output, progress=show_progress
        )
        summary = {
            "tool": report.tool_name,
            "robot": robot_name,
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
        _stop_daemons()
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
