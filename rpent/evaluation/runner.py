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

"""Generic runner and replay-bundle loader for ``ToolEvalSpec`` evaluators."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, Generic

from rpent.evaluation.tool import (
    REPLAY_BUNDLE_SCHEMA_VERSION,
    CaseT,
    EpisodeRuntime,
    EvalInfrastructureError,
    ReplayBundle,
    ReplayCaseRecord,
    ToolEvalSpec,
    parse_case_int,
)


def _parse_replay_bundle(
    raw: dict[str, Any],
    spec: ToolEvalSpec[CaseT],
) -> ReplayBundle[CaseT]:
    """Validate a trajectory replay JSON bundle and parse each case with ``spec``."""
    schema_version = raw.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or schema_version != REPLAY_BUNDLE_SCHEMA_VERSION
    ):
        raise ValueError(
            f"replay bundle schema_version must be {REPLAY_BUNDLE_SCHEMA_VERSION}, "
            f"got {schema_version!r}"
        )
    if raw.get("tool_name") != spec.tool_name:
        raise ValueError(
            f"replay bundle tool_name must be {spec.tool_name!r}, "
            f"got {raw.get('tool_name')!r}"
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

    records: list[ReplayCaseRecord] = []
    cases: list[CaseT] = []
    for item in raw_cases:
        raw_case_id = item.get("case_id")
        episode_id = str(item["episode_id"])
        episode = episodes.get(episode_id)
        if not isinstance(episode, dict):
            raise ValueError(
                f"case {raw_case_id!r} references missing episode {episode_id!r}"
            )
        ep_actions = episode.get("actions") or []
        prefix_start = parse_case_int(
            item.get("prefix_start", 0), "prefix_start", case_id=raw_case_id
        )
        prefix_len = parse_case_int(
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
        raw_tool_args = item.get("tool_args")
        tool_args = dict(raw_tool_args) if isinstance(raw_tool_args, dict) else {}
        raw_before = item.get("expected_before_xyz")
        expected_before_xyz = (
            (float(raw_before[0]), float(raw_before[1]), float(raw_before[2]))
            if isinstance(raw_before, (list, tuple)) and len(raw_before) >= 3
            else None
        )
        record = ReplayCaseRecord(
            case_id=str(item["case_id"]),
            episode_id=episode_id,
            prefix_actions=tuple(ep_actions[prefix_start : prefix_start + prefix_len]),
            tool_args=tool_args,
            expected_before_xyz=expected_before_xyz,
            source=dict(item.get("source") or {}),
            tags=dict(item.get("tags") or {}),
        )
        records.append(record)
        cases.append(spec.parse_case(record))
    return ReplayBundle(
        tool_name=spec.tool_name,
        robot=robot,
        episodes=episodes,
        cases=cases,
        records=tuple(records),
    )


def load_replay_bundle(
    path: Path | str,
    spec: ToolEvalSpec[CaseT],
) -> ReplayBundle[CaseT]:
    """Load and validate a replay bundle JSON file for ``spec``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            f"replay bundle file must contain a JSON object, got {type(raw).__name__}"
        )
    return _parse_replay_bundle(raw, spec)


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


class ToolEvalRunner(Generic[CaseT]):
    """Run a ``ToolEvalSpec`` against a replay bundle with managed env lifecycles."""

    def __init__(self, spec: ToolEvalSpec[CaseT]) -> None:
        """Bind ``spec`` to a generic replay evaluation runner."""
        self.spec = spec

    def load_bundle(self, path: Path | str) -> ReplayBundle[CaseT]:
        """Load and parse a replay bundle JSON using ``self.spec``."""
        return load_replay_bundle(path, self.spec)

    def run(
        self,
        argv: Sequence[str] | None = None,
        *,
        prog: str | None = None,
    ) -> int:
        """Parse CLI flags, manage robot env daemons, run evaluation, and report JSON."""
        from rpent.dashboard.events import NullDashboardEventSink
        from rpent.robots import get_robot_spec

        tool_name = self.spec.tool_name
        resolved_prog = prog or f"rpent-tool-eval {tool_name}"
        argv_list = list(sys.argv[1:] if argv is None else argv)

        probe = argparse.ArgumentParser(add_help=False)
        probe.add_argument("--robot", default=None)
        probe.add_argument("--cases", type=Path, default=None)
        known, _ = probe.parse_known_args(argv_list)

        bundle: ReplayBundle[CaseT] | None = None
        if known.cases is not None:
            if known.cases.is_file():
                bundle = self.load_bundle(known.cases)
            elif "-h" not in argv_list and "--help" not in argv_list:
                raise FileNotFoundError(f"cases file not found: {known.cases}")

        if (
            bundle is not None
            and known.robot is not None
            and known.robot != bundle.robot
        ):
            raise ValueError(
                f"--robot {known.robot!r} does not match replay bundle robot {bundle.robot!r}"
            )
        robot_name = known.robot or (bundle.robot if bundle is not None else None)

        parser = argparse.ArgumentParser(
            prog=resolved_prog,
            description=self.spec.description,
        )
        parser.add_argument(
            "--cases",
            type=Path,
            required=True,
            help=f"Replay bundle JSON exported by `rpent-flywheel tool-cases {tool_name}`.",
        )
        parser.add_argument(
            "--robot",
            default=bundle.robot if bundle is not None else None,
            help="Optional robot name check (inferred automatically from the replay bundle).",
        )
        parser.add_argument(
            "--output", type=Path, default=None, help="Report JSON path."
        )
        parser.add_argument(
            "--no-progress",
            action="store_true",
            help="Disable live progress output on stderr.",
        )
        if self.spec.add_cli_args is not None:
            self.spec.add_cli_args(parser)
        if robot_name is None:
            parser.parse_args(argv_list)
            return 2

        robot_spec = get_robot_spec(robot_name)
        if self.spec.validate_robot is not None:
            self.spec.validate_robot(robot_spec)

        robot_spec.add_cli_args(parser, True)
        args = parser.parse_args(argv_list)

        assert bundle is not None, "--cases must supply a replay bundle"
        replay_spec = robot_spec.replay
        respawn_env_per_case = (
            replay_spec.respawn_env_per_case if replay_spec is not None else False
        )
        if (
            any(record.prefix_actions for record in bundle.records)
            and replay_spec is None
        ):
            raise ValueError(
                f"robot {robot_name!r} does not declare a replay spec for prefix actions"
            )
        if vars(args).get("env_endpoint") is not None:
            if respawn_env_per_case:
                raise ValueError(
                    f"--env-endpoint is not supported for {robot_name!r} replay evaluation "
                    "because each case requires respawning a fresh environment process"
                )
            active_episodes = {record.episode_id for record in bundle.records}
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
            temp_ctx = tempfile.TemporaryDirectory(
                prefix=f"{tool_name}_eval_{robot_name}_"
            )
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

            def _switch_episode(episode_id: str) -> EpisodeRuntime:
                """Restart the robot env for ``episode_id`` and return runtime hooks."""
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
                        f"{prefix}[{tool_name}] starting {robot_name} env ({ep_tag})...\n"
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
                        f"[{tool_name}] env ready ({ep_tag}, "
                        f"{time.perf_counter() - env_started:.1f}s)\n"
                    )
                    sys.stderr.flush()
                env = runtime_kwargs.get("env") or runtime_kwargs["env_client"]
                active_env = env if ep_daemons else None
                replay_fn = (
                    partial(replay_spec.replay_actions, env)
                    if replay_spec is not None
                    else None
                )
                return EpisodeRuntime(
                    env=env,
                    reset_fn=env.reset,
                    replay_fn=replay_fn,
                )

            evaluator = self.spec.create_evaluator(robot_spec, _switch_episode, args)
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
