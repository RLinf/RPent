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

"""Pure Python orchestrator for running ``ToolEvalSpec`` evaluators."""

from __future__ import annotations

import argparse
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.evaluation.replay import ReplayBundle
from rpent.evaluation.result import write_json_atomic
from rpent.evaluation.tool import (
    CaseResult,
    EvalCase,
    EvalInfrastructureError,
    EvalReport,
    EvalRuntime,
    ToolEvalSpec,
    ToolEvaluator,
    summarize_report,
)
from rpent.utils.logging import get_logger, scoped_output_dir

if TYPE_CHECKING:
    from rpent.robots.robot_spec import RobotSpec

logger = get_logger("tool_eval")


def _split_runtime_components(
    components: Sequence[str],
    robot_spec: RobotSpec,
    args: argparse.Namespace,
) -> tuple[set[str], set[str]]:
    """Split requested runtime components into ``(shared, unique)`` sets."""
    if not components:
        return set(), set()
    scope_map: dict[str, str] = {}
    if robot_spec.resolve_dashboard is not None:
        dashboard = robot_spec.resolve_dashboard(args)
        scope_map = {
            item["name"]: item["scope"] for item in dashboard["runtime_components"]
        }
    shared: set[str] = set()
    unique: set[str] = set()
    for name in components:
        scope = scope_map.get(name, "unique" if name == "env" else "shared")
        if scope == "unique":
            unique.add(name)
        else:
            shared.add(name)
    return shared, unique


def _overlay_scene_args(
    base_args: argparse.Namespace,
    env_config: Mapping[str, Any],
    scene_arg_keys: Sequence[str],
) -> argparse.Namespace:
    """Apply only the robot's declared scene overrides to a copy of the CLI arguments."""
    ep_args = argparse.Namespace(**vars(base_args))
    for key in scene_arg_keys:
        if key in env_config and env_config[key] is not None:
            setattr(ep_args, key, env_config[key])
    return ep_args


def _close_owned_env(env: Any) -> None:
    """Close an owned environment client if it exposes a ``close`` hook."""
    if env is None:
        return
    close_fn = getattr(env, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            logger.warning("Failed to close owned env client", exc_info=True)


def _stop_daemons(daemons: list[Any]) -> None:
    """Stop owned daemons in reverse startup order."""
    while daemons:
        daemon = daemons.pop()
        try:
            daemon.stop()
        except Exception:
            logger.warning("Failed to stop owned daemon", exc_info=True)


def _tool_validation_errors(exc: BaseException) -> list[dict[str, Any]] | None:
    """Return structured tool-argument errors normalized for JSON reports."""
    from rpent.tools.base import ToolValidationError

    if not isinstance(exc, ToolValidationError):
        return None
    errors: list[dict[str, Any]] = []
    for error in exc.errors:
        normalized = dict(error)
        loc = normalized.get("loc")
        if isinstance(loc, tuple):
            normalized["loc"] = list(loc)
        errors.append(normalized)
    return errors


def _save_partial_report(
    output_path: Path | str,
    evaluator: ToolEvaluator,
    results: Sequence[CaseResult],
    *,
    planned_total: int,
    aborted_case_id: str,
    error: EvalInfrastructureError,
) -> None:
    """Save completed cases without masking the infrastructure error."""
    try:
        path = Path(output_path).with_suffix(".partial.json")
        report = summarize_report(
            evaluator.tool_name, results, metadata=evaluator.metadata()
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            path,
            {
                "status": "aborted",
                "planned_total": planned_total,
                "aborted_case_id": aborted_case_id,
                "error": str(error),
                "report": report.to_dict(),
            },
        )
    except Exception:
        logger.warning(
            "Failed to save partial evaluation report for %s",
            output_path,
            exc_info=True,
        )
        return
    logger.warning(
        "Saved partial evaluation report to %s (%d/%d cases completed)",
        path,
        report.total,
        planned_total,
    )


def run_cases(
    evaluator: ToolEvaluator,
    cases: Sequence[EvalCase],
    *,
    prepare_case: Callable[
        [EvalCase], EvalRuntime | AbstractContextManager[EvalRuntime]
    ]
    | None = None,
    output_path: Path | str | None = None,
) -> EvalReport:
    """Evaluate cases and optionally save a JSON report.

    ``prepare_case`` may return a borrowed runtime or a context manager that
    owns the case's resources for the duration of ``evaluate_case``.
    On infrastructure failure, save any completed cases to a separate
    ``.partial.json`` file when an output path was supplied, then re-raise.
    """
    results: list[CaseResult] = []
    total = len(cases)
    for index, case in enumerate(cases, start=1):
        started = time.perf_counter()
        try:
            prepared = prepare_case(case) if prepare_case is not None else EvalRuntime()
            scope = (
                nullcontext(prepared) if isinstance(prepared, EvalRuntime) else prepared
            )
            with scope as runtime:
                result = evaluator.evaluate_case(case, runtime)
            details = dict(result.details)
            if case.source:
                details.setdefault("source", dict(case.source))
            result = replace(
                result,
                elapsed_s=round(time.perf_counter() - started, 4),
                tags=result.tags or dict(case.tags),
                details=details,
            )
        except EvalInfrastructureError as exc:
            if output_path is not None and results:
                _save_partial_report(
                    output_path,
                    evaluator,
                    results,
                    planned_total=total,
                    aborted_case_id=case.case_id,
                    error=exc,
                )
            raise
        except Exception as exc:
            details = {"error": str(exc)}
            validation_errors = _tool_validation_errors(exc)
            if validation_errors is not None:
                details["errors"] = validation_errors
            if case.source:
                details["source"] = dict(case.source)
            result = CaseResult(
                case_id=case.case_id,
                success=False,
                failure_reason=f"exception:{type(exc).__name__}",
                elapsed_s=round(time.perf_counter() - started, 4),
                tags=dict(case.tags),
                details=details,
            )
        results.append(result)
        status = (
            "PASS" if result.success else f"FAIL:{result.failure_reason or 'unknown'}"
        )
        logger.info(
            "[%s] [%d/%d] %s %s (%.2fs)",
            evaluator.tool_name,
            index,
            total,
            case.case_id,
            status,
            result.elapsed_s,
        )

    report = summarize_report(
        evaluator.tool_name,
        results,
        metadata=evaluator.metadata(),
    )
    if output_path is not None:
        report.save(output_path)
    return report


def run_tool_eval(
    spec: ToolEvalSpec,
    bundle: ReplayBundle,
    *,
    robot_spec: RobotSpec,
    args: argparse.Namespace,
    log_dir: Path | str | None = None,
    output_path: Path | str | None = None,
) -> EvalReport:
    """Manage robot services and prefix replay while evaluating ``bundle`` with ``spec``."""
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.robots import RunConfig, get_toolkit

    base_args = argparse.Namespace(**vars(args))
    if not any(comp in spec.runtime_components for comp in ("vla", "wam")):
        base_args.no_am = True
    evaluator = spec.create_evaluator(robot_spec, base_args)

    replay_spec = robot_spec.replay
    respawn_env_per_case = (
        replay_spec.respawn_env_per_case if replay_spec is not None else False
    )
    scene_arg_keys = replay_spec.scene_arg_keys if replay_spec is not None else ()
    if any(case.prefix_actions for case in bundle.cases) and replay_spec is None:
        raise ValueError(
            f"robot {robot_spec.name!r} does not declare a replay spec for prefix actions"
        )

    needs_env = "env" in spec.runtime_components
    active_episodes = {
        case.episode_id for case in bundle.cases if case.episode_id is not None
    }
    if needs_env and replay_spec and replay_spec.unsupported_scene_flags:
        for episode_id, episode in bundle.episodes.items():
            if episode_id not in active_episodes:
                continue
            env_config = episode.get("env_config") or {}
            ep_args = _overlay_scene_args(base_args, env_config, scene_arg_keys)
            if flag := replay_spec.unsupported_scene_flag(vars(ep_args)):
                remedy = (
                    "Re-export the cases to exclude unsupported trajectories."
                    if env_config.get(flag) is True
                    else "Omit the flag from the replay command."
                )
                raise ValueError(
                    f"{robot_spec.name} episode {episode_id!r} cannot be replayed "
                    f"with --{flag.replace('_', '-')} enabled. {remedy}"
                )

    if needs_env and vars(args).get("env_endpoint") is not None:
        if respawn_env_per_case:
            raise ValueError(
                f"--env-endpoint is not supported for {robot_spec.name!r} replay "
                "evaluation because each case requires respawning a fresh env process"
            )
        if len(active_episodes) > 1:
            raise ValueError(
                "--env-endpoint cannot be used with a multi-episode replay bundle "
                f"({len(active_episodes)} episodes); let rpent-tool-eval spawn each env"
            )

    shared_components, unique_components = _split_runtime_components(
        spec.runtime_components, robot_spec, base_args
    )

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if log_dir is not None:
        resolved_log_dir = Path(log_dir).resolve()
        resolved_log_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(
            prefix=f"{spec.tool_name}_eval_{robot_spec.name}_"
        )
        resolved_log_dir = Path(temp_ctx.name)

    shared_daemons: list[Any] = []
    shared_services: dict[str, Any] = {}
    unique_daemons: list[Any] = []
    unique_services: dict[str, Any] = {}
    active_env: Any = None
    active_owned_env: Any = None
    active_episode_id: str | None = None
    spawn_index = 0

    def _teardown_unique() -> None:
        nonlocal active_env, active_owned_env, active_episode_id, unique_services
        _close_owned_env(active_owned_env)
        active_owned_env = None
        active_env = None
        active_episode_id = None
        unique_services = {}
        _stop_daemons(unique_daemons)

    try:
        if shared_components and bundle.cases:
            shared_log_dir = resolved_log_dir / "shared"
            shared_log_dir.mkdir(parents=True, exist_ok=True)
            try:
                started_daemons, started_kwargs = robot_spec.init_runtime(
                    base_args,
                    shared_log_dir,
                    NullDashboardEventSink(),
                    set(shared_components),
                )
            except Exception as exc:
                raise EvalInfrastructureError(
                    f"failed to start {robot_spec.name} shared components "
                    f"{sorted(shared_components)}: {exc}"
                ) from exc
            shared_daemons.extend(started_daemons)
            shared_services.update(started_kwargs)

        def _prepare_env(case: EvalCase) -> EvalRuntime:
            nonlocal active_env, active_owned_env, active_episode_id
            nonlocal unique_services, spawn_index

            if not unique_components:
                return EvalRuntime(env=None, services=dict(shared_services))

            if case.episode_id is None or case.episode_id not in bundle.episodes:
                raise EvalInfrastructureError(
                    f"case {case.case_id!r} requires a valid episode_id for unique "
                    f"runtime components {sorted(unique_components)}"
                )

            if respawn_env_per_case or case.episode_id != active_episode_id:
                _teardown_unique()
                spawn_index += 1
                episode = bundle.episodes[case.episode_id]
                ep_args = _overlay_scene_args(
                    base_args, episode.get("env_config") or {}, scene_arg_keys
                )
                ep_tag = str(episode.get("recipe_tag") or case.episode_id[:12])
                safe_name = f"{ep_tag}_{case.episode_id[:8]}".replace("/", "_")
                if respawn_env_per_case:
                    safe_name = f"{safe_name}_c{spawn_index:03d}"
                ep_log_dir = resolved_log_dir / "episodes" / safe_name
                ep_log_dir.mkdir(parents=True, exist_ok=True)
                logger.info(
                    "[%s] starting %s runtime (%s)...",
                    spec.tool_name,
                    robot_spec.name,
                    ep_tag,
                )
                try:
                    ep_daemons, ep_kwargs = robot_spec.init_runtime(
                        ep_args,
                        ep_log_dir,
                        NullDashboardEventSink(),
                        set(unique_components),
                    )
                except Exception as exc:
                    raise EvalInfrastructureError(
                        f"failed to start {robot_spec.name} runtime ({ep_tag}): {exc}"
                    ) from exc
                unique_daemons.extend(ep_daemons)
                unique_services = dict(ep_kwargs)
                if needs_env:
                    env = ep_kwargs.get("env") or ep_kwargs.get("env_client")
                    if env is None:
                        raise EvalInfrastructureError(
                            f"{robot_spec.name} init_runtime did not return an env client"
                        )
                    active_env = env
                    active_owned_env = env if ep_daemons else None
                active_episode_id = case.episode_id

            if needs_env:
                try:
                    active_env.reset()
                    if case.prefix_actions:
                        assert replay_spec is not None
                        replay_spec.replay_actions(active_env, case.prefix_actions)
                except Exception as exc:
                    raise EvalInfrastructureError(
                        f"failed to prepare {robot_spec.name} episode {case.episode_id!r} "
                        f"for case {case.case_id!r}: {exc}"
                    ) from exc

            return EvalRuntime(
                env=active_env,
                services={**shared_services, **unique_services},
            )

        case_numbers = count(1)

        @contextmanager
        def _prepare_case(case: EvalCase) -> Iterator[EvalRuntime]:
            runtime = _prepare_env(case)
            case_dir = resolved_log_dir / "cases" / f"{next(case_numbers):06d}"
            with scoped_output_dir(case_dir):
                try:
                    case_dir.mkdir(parents=True, exist_ok=True)
                    episode = (
                        bundle.episodes[case.episode_id] if case.episode_id else {}
                    )
                    config = RunConfig(
                        recipe_tag=episode.get("recipe_tag")
                        or case.episode_id
                        or case.case_id,
                        output_dir=case_dir,
                        prompt_vars={},
                        task_desc=dict(episode.get("task_desc") or {}),
                        use_memory=False,
                    )
                    defaults = replay_spec.toolkit_defaults if replay_spec else {}
                    toolkit = get_toolkit(
                        robot_spec.name,
                        runtime_kwargs={**defaults, **runtime.services},
                        dashboard_events=NullDashboardEventSink(),
                        config=config,
                        mode="evaluation",
                        state_output_dir=case_dir,
                    )
                except Exception as exc:
                    raise EvalInfrastructureError(
                        f"failed to build {robot_spec.name} toolkit for case "
                        f"{case.case_id!r} in episode {case.episode_id!r}: {exc}"
                    ) from exc
                with closing(toolkit):
                    yield replace(runtime, toolkit=toolkit)

        return run_cases(
            evaluator,
            bundle.cases,
            prepare_case=_prepare_case if spec.requires_toolkit else _prepare_env,
            output_path=output_path,
        )
    finally:
        _teardown_unique()
        _stop_daemons(shared_daemons)
        if temp_ctx is not None:
            temp_ctx.cleanup()
