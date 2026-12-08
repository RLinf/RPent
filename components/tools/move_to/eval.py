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
    EvalCase,
    EvalInfrastructureError,
    ToolEvaluator,
)


@dataclass(frozen=True)
class MoveToEvalCase(EvalCase):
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
        respawn_env_per_case: bool = False,
        robot_name: str | None = None,
    ) -> None:
        """Configure the evaluator with a ``MoveToSpec`` and environment hooks."""
        self.spec = spec
        self.adapter = adapter
        self._adapter_factory = adapter_factory
        self._reset_fn = reset_fn
        self._replay_fn = replay_fn
        self._switch_episode_fn = switch_episode_fn
        self._respawn_env_per_case = respawn_env_per_case
        self._active_episode_id: str | None = None
        self._last_replay_error_m: float | None = None
        self.robot_name = robot_name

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

    def setup_case(self, case: MoveToEvalCase) -> None:
        """Reset the environment and replay any recorded prefix actions before ``case``."""
        self._last_replay_error_m = None
        if (
            self._switch_episode_fn is not None
            and case.episode_id is not None
            and (
                self._respawn_env_per_case or case.episode_id != self._active_episode_id
            )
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
        """Read the active end-effector position from the bound motion adapter."""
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
        """Grade arrival and record tracking and replay error metrics."""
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
        if self._last_replay_error_m is not None:
            metrics["replay_before_error_m"] = self._last_replay_error_m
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


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    """Return the first non-``None`` value matching any candidate key."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _parse_int(value: Any, field_name: str, *, case_id: Any) -> int:
    """Require a non-bool integer for replay bundle fields."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"case {case_id!r} field {field_name!r} must be an integer, got {value!r}"
        )
    return value


def _parse_replay_bundle(raw: dict[str, Any]) -> ReplayBundle:
    """Validate and parse a trajectory replay JSON bundle into ``ReplayBundle``."""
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
        raw_case_id = item.get("case_id")
        episode_id = str(item["episode_id"])
        episode = episodes.get(episode_id)
        if not isinstance(episode, dict):
            raise ValueError(
                f"case {raw_case_id!r} references missing episode {episode_id!r}"
            )
        ep_actions = episode.get("actions") or []
        prefix_start = _parse_int(
            item.get("prefix_start", 0), "prefix_start", case_id=raw_case_id
        )
        prefix_len = _parse_int(
            item.get("prefix_len", 0), "prefix_len", case_id=raw_case_id
        )
        if (
            prefix_start < 0
            or prefix_len < 0
            or prefix_start + prefix_len > len(ep_actions)
        ):
            raise ValueError(
                f"case {raw_case_id!r} prefix slice [{prefix_start}:{prefix_start + prefix_len}] "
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
                arm=tool_args.get("arm"),
                target_yaw=None if raw_yaw is None else float(raw_yaw),
                quat_wxyz=quat_wxyz,
                gripper=tool_args.get("gripper"),
                pos_tol_m=None if raw_pos_tol is None else float(raw_pos_tol),
                rot_tol_rad=None if raw_rot_tol is None else float(raw_rot_tol),
                step_clip_m=None if raw_step_clip is None else float(raw_step_clip),
                yaw_step_clip_rad=None if raw_yaw_clip is None else float(raw_yaw_clip),
                action_scale=(
                    None if raw_action_scale is None else float(raw_action_scale)
                ),
                max_steps=(
                    None
                    if raw_max_steps is None
                    else _parse_int(raw_max_steps, "max_steps", case_id=raw_case_id)
                ),
                substeps=(
                    None
                    if raw_substeps is None
                    else _parse_int(raw_substeps, "substeps", case_id=raw_case_id)
                ),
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
    """Overlay episode scene config onto CLI args without overwriting host flags."""
    ep_args = argparse.Namespace(**vars(base_args))
    for key, value in env_config.items():
        if key in {"robot_name", "cuda_device"} or key.endswith(
            ("_cuda_device", "_endpoint")
        ):
            continue
        setattr(ep_args, key, value)
    return ep_args


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str = "rpent-tool-eval move_to",
) -> int:
    """Spawn or connect to a robot's ``env`` service and evaluate ``move_to``."""
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.robots import get_robot_spec

    argv_list = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--robot", default=None)
    probe.add_argument("--cases", type=Path, default=None)
    known, _ = probe.parse_known_args(argv_list)

    bundle: ReplayBundle | None = None
    if known.cases is not None:
        if known.cases.is_file():
            bundle = load_replay_bundle(known.cases)
        elif "-h" not in argv_list and "--help" not in argv_list:
            raise FileNotFoundError(f"cases file not found: {known.cases}")

    if bundle is not None and known.robot is not None and known.robot != bundle.robot:
        raise ValueError(
            f"--robot {known.robot!r} does not match replay bundle robot {bundle.robot!r}"
        )
    robot_name = known.robot or (bundle.robot if bundle is not None else None)

    parser = argparse.ArgumentParser(
        prog=prog,
        description="Evaluate move_to against a flywheel trajectory replay bundle.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        required=True,
        help="Replay bundle JSON exported by `rpent-flywheel tool-cases move_to`.",
    )
    parser.add_argument(
        "--robot",
        default=bundle.robot if bundle is not None else None,
        help="Optional robot name check (inferred automatically from the replay bundle).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Report JSON path.")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable live progress output on stderr.",
    )
    if robot_name is None:
        parser.parse_args(argv_list)
        return 2

    robot_spec = get_robot_spec(robot_name)
    move_to_spec = robot_spec.tool_specs.get("move_to")
    if not isinstance(move_to_spec, MoveToSpec) or move_to_spec.bind_adapter is None:
        raise ValueError(f"robot {robot_name!r} does not declare a move_to tool spec")

    robot_spec.add_cli_args(parser, True)
    args = parser.parse_args(argv_list)

    assert bundle is not None, "--cases must supply a replay bundle"
    replay_spec = robot_spec.replay
    respawn_env_per_case = (
        replay_spec.respawn_env_per_case if replay_spec is not None else False
    )
    if any(case.prefix_actions for case in bundle.cases) and replay_spec is None:
        raise ValueError(
            f"robot {robot_name!r} does not declare a replay spec for prefix actions"
        )
    if vars(args).get("env_endpoint") is not None:
        if respawn_env_per_case:
            raise ValueError(
                f"--env-endpoint is not supported for {robot_name!r} replay evaluation "
                "because each case requires respawning a fresh environment process"
            )
        active_episodes = {
            case.episode_id for case in bundle.cases if case.episode_id is not None
        }
        if len(active_episodes) > 1:
            raise ValueError(
                "--env-endpoint cannot be used with a multi-episode replay bundle "
                f"({len(active_episodes)} episodes); let rpent-tool-eval spawn each episode env"
            )

    if args.output is not None:
        log_dir = args.output.parent
        log_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"move_to_eval_{robot_name}_")
        log_dir = Path(temp_ctx.name)

    daemons: list[Any] = []
    active_env: Any = None
    spawn_index = 0
    show_progress = not args.no_progress

    def _stop_daemons() -> None:
        """Close the active env client and stop owned daemons in reverse order."""
        nonlocal active_env
        if active_env is not None:
            close_fn = getattr(active_env, "close", None)
            active_env = None
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        while daemons:
            daemon = daemons.pop()
            try:
                daemon.stop()
            except Exception:
                pass

    try:

        def _switch_episode(episode_id: str):
            """Restart the robot environment for ``episode_id`` and return evaluator hooks."""
            nonlocal active_env, spawn_index
            _stop_daemons()
            spawn_index += 1
            episode = bundle.episodes[episode_id]
            ep_args = _overlay_env_config(args, episode.get("env_config") or {})
            ep_tag = str(episode.get("recipe_tag") or episode_id[:12])
            safe_name = f"{ep_tag}_{episode_id[:8]}".replace("/", "_")
            if respawn_env_per_case:
                safe_name = f"{safe_name}_c{spawn_index:03d}"
            ep_log_dir = log_dir / "episodes" / safe_name
            ep_log_dir.mkdir(parents=True, exist_ok=True)
            if show_progress:
                prefix = "\n" if sys.stderr.isatty() else ""
                sys.stderr.write(
                    f"{prefix}[move_to] starting {robot_name} env ({ep_tag})...\n"
                )
                sys.stderr.flush()
            env_started = time.perf_counter()
            try:
                ep_daemons, runtime_kwargs = robot_spec.init_runtime(
                    ep_args,
                    ep_log_dir,
                    NullDashboardEventSink(),
                    {"env"},
                )
            except Exception as exc:
                raise EvalInfrastructureError(
                    f"failed to start {robot_name} env ({ep_tag}): {exc}"
                ) from exc
            daemons.extend(ep_daemons)
            if show_progress:
                sys.stderr.write(
                    f"[move_to] env ready ({ep_tag}, {time.perf_counter() - env_started:.1f}s)\n"
                )
                sys.stderr.flush()
            env = runtime_kwargs.get("env") or runtime_kwargs["env_client"]
            active_env = env if ep_daemons else None
            adapter_factory = partial(move_to_spec.bind_adapter, env=env)
            replay_fn = (
                partial(replay_spec.replay_actions, env)
                if replay_spec is not None
                else None
            )
            return adapter_factory, env.reset, replay_fn

        evaluator = MoveToEvaluator(
            spec=move_to_spec,
            switch_episode_fn=_switch_episode,
            respawn_env_per_case=respawn_env_per_case,
            robot_name=robot_name,
        )
        try:
            report = evaluator.evaluate(
                bundle.cases, output_path=args.output, progress=show_progress
            )
        except EvalInfrastructureError as exc:
            print(f"rpent-tool-eval: {exc}", file=sys.stderr)
            return 1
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
