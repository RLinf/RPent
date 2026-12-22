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

"""CLI orchestration for one long-lived Dashboard Session."""

from __future__ import annotations

import argparse
import copy
import json
import shlex
import sys
import threading
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.cli.inference import snapshot_args
from rpent.cli.main import (
    _handoff_message,
    _serialize_messages,
    _with_shared_mcp_servers,
)
from rpent.cli.policy import build_model_overrides, configure_policy, planner_policy
from rpent.dashboard.events import RunStartedEvent
from rpent.dashboard.session import DashboardSessionController, DashboardTaskCancelled
from rpent.evaluation import RunFinalizationContext
from rpent.memory import MemoryManager
from rpent.planner.base import (
    PlannerResult,
    build_planner,
    exploration_handoff,
)
from rpent.planner.stop import resolve_stop_info
from rpent.robots import get_toolkit
from rpent.robots.runtime import select_runtime_components
from rpent.session.planner_capture import (
    end_planner_task,
    start_planner_task,
    task_config_snapshot,
)
from rpent.utils.config import get_memory_dir
from rpent.utils.logging import get_logger, init_output_dir

if TYPE_CHECKING:
    from rpent.dashboard.state import ClaimedTask, DashboardState
    from rpent.robots.robot_spec import RobotSpec
    from rpent.utils.daemon import ProcessDaemon

logger = get_logger("agent")


def run_dashboard_session(
    args: argparse.Namespace,
    robot_spec: RobotSpec,
    *,
    parser: argparse.ArgumentParser,
) -> int:
    """Run one long-lived Dashboard Session with sequential fresh TaskRuns."""
    if robot_spec.resolve_dashboard is None:
        parser.error(f"robot {robot_spec.name!r} does not support Dashboard control")
    try:
        dashboard_spec = robot_spec.resolve_dashboard(args)
    except ValueError as exc:
        parser.error(str(exc))
    if (
        robot_spec.is_real_robot
        and not dashboard_spec.get("external_env", False)
        and not robot_spec.supports_human_interactive_exploration
    ):
        parser.error(
            "Physical Dashboard control requires a robot runtime with human confirmation."
        )
    from rpent.dashboard.server import DashboardServer
    from rpent.dashboard.state import DashboardState
    from rpent.utils.config import get_repo_root

    runtime_components = select_runtime_components(
        args, dashboard_spec["runtime_components"]
    )
    dashboard_spec = {**dashboard_spec, "runtime_components": runtime_components}
    shared_components = {
        component["name"]
        for component in runtime_components
        if component["scope"] == "shared"
    }
    unique_components = {
        component["name"]
        for component in runtime_components
        if component["scope"] == "unique"
    }

    if getattr(args, "env_endpoint", None) is not None and not (
        dashboard_spec.get("external_env", False)
        or (
            robot_spec.is_real_robot
            and robot_spec.supports_human_interactive_exploration
        )
    ):
        parser.error(
            "Dashboard task control cannot use --env-endpoint because each "
            "TaskRun requires a fresh owned env_server"
        )
    if dashboard_spec.get("external_env", False) and not getattr(
        args, "env_endpoint", None
    ):
        parser.error(
            "--env-endpoint is required for this external-environment Dashboard"
        )
    if args.planner == "api" and not args.model:
        parser.error("--model is required when --planner=api")
    if (
        args.planner == "stateless"
        and getattr(args, "stateless_backend", "codex") == "api"
        and not args.model
    ):
        parser.error(
            "--model is required when --planner=stateless --stateless-backend=api"
        )

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        session_root = get_repo_root() / "logs" / f"{timestamp}_dashboard_session"
    else:
        session_root = Path(args.output_dir)
    session_root = init_output_dir(session_root, verbose=args.verbose)
    logger.info("physical agent cmd: %s", shlex.join([sys.executable, *sys.argv]))

    state = DashboardState(
        output_dir=session_root,
        dashboard_spec=dashboard_spec,
    )
    dashboard_server = DashboardServer(
        host=args.dashboard_host,
        port=args.dashboard_port,
        language=args.dashboard_language,
        state=state,
        planner=args.planner,
        model=args.model,
        base_url=args.base_url,
    )
    dashboard_url = dashboard_server.start()
    print(f"Dashboard: {dashboard_url}", flush=True)
    logger.info("Dashboard: %s", dashboard_url)

    # Shared robot services may validate memory before a task is claimed.
    # Robots with a preparation hook select memory at each task boundary instead.
    if (
        getattr(args, "policy_mode", "tools") == "tools"
        and robot_spec.prepare_memory is None
        and not getattr(args, "explore", False)
        and getattr(args, "memory_profile", "hf") == "hf"
    ):
        if args.memory_repo is not None:
            from rpent.memory.source import prepare_explicit_source

            args.memory_dir = str(
                prepare_explicit_source(args.memory_repo, robot_spec.name)
            )
        else:
            MemoryManager(get_memory_dir(robot_spec.name)).sync(
                remote_repo=robot_spec.memory_repo_id,
            )

    controller = DashboardSessionController(
        state=state,
        start_shared=lambda: robot_spec.init_runtime(
            args,
            session_root,
            state,
            shared_components,
        ),
        run_task=lambda claimed, shared: _run_dashboard_task(
            args=args,
            robot_spec=robot_spec,
            state=state,
            claimed=claimed,
            shared_runtime_kwargs=shared,
            unique_components=unique_components,
            session_root=session_root,
        ),
    )
    try:
        controller.run()
        if state.session_state == "fatal":
            logger.error(
                "Dashboard Session is fatal. Still serving at %s; "
                "press Ctrl+C to stop.",
                dashboard_url,
            )
            threading.Event().wait()
    except KeyboardInterrupt:
        state.request_shutdown()
    return int(state.session_state == "fatal")


def _run_dashboard_task(
    *,
    args: argparse.Namespace,
    robot_spec: RobotSpec,
    state: DashboardState,
    claimed: ClaimedTask,
    shared_runtime_kwargs: dict[str, Any],
    unique_components: set[str],
    session_root: Path,
) -> str | None:
    """Execute one fresh Dashboard TaskRun against Session-owned services."""
    human_interactive_run = (
        robot_spec.is_real_robot and robot_spec.supports_human_interactive_exploration
    )
    task_args = copy.copy(args)
    for name, value in claimed.request.items():
        setattr(task_args, name, value)
    if task_args.explore and not robot_spec.supports_exploration:
        raise ValueError(f"--explore is not supported for robot {robot_spec.name!r}")
    if task_args.explore and getattr(task_args, "policy_mode", "tools") == "code":
        raise ValueError("--policy-mode code cannot be used with --explore")
    task_args.output_dir = str(claimed.output_dir)
    run_config = _with_shared_mcp_servers(
        robot_spec.parse_config(task_args),
        getattr(task_args, "shared_mcp_servers", ()),
    )
    run_config = configure_policy(run_config, task_args)
    from rpent.memory.loading import prepare_run_memory

    if getattr(task_args, "policy_mode", "tools") == "tools":
        prepare_run_memory(task_args, robot_spec, run_config)
    output_dir = init_output_dir(run_config.output_dir, verbose=args.verbose)

    recipe_tag = run_config.recipe_tag
    finish_result = None
    messages: list[dict] = []
    stats: dict = {}
    agent_error: str | None = None
    stop_info: dict | None = None
    stop_reason: str | None = None
    task_daemons: list[ProcessDaemon] = []
    recipe_path = ""
    started = time.time()
    solved = False
    memory_manager = None
    environment_success = None
    environment_metrics: dict = {}
    task_state, result = None, None
    task_exception: BaseException | None = None
    cancelled_reason: str | None = None

    def record_failure(exc: Exception, *, cleanup: bool = False) -> None:
        nonlocal agent_error, stop_info, task_exception
        diagnostic = f"{type(exc).__name__}: {exc}"
        if not agent_error:
            agent_error = diagnostic
        elif diagnostic not in agent_error:
            agent_error += f"; {diagnostic}"
        task_exception = task_exception or exc
        boundary = stop_info if stop_info is not None else stats.get("stop_info")
        stop_info = {
            **(boundary if isinstance(boundary, Mapping) else {}),
            "category": "error",
        }
        if cleanup:
            stop_info["cleanup_complete"] = False

    try:
        task_daemons, task_runtime_kwargs = robot_spec.init_runtime(
            task_args,
            output_dir,
            state,
            unique_components,
        )
        if not state.task_replacement_requested:
            runtime_kwargs = {
                **task_runtime_kwargs,
                **shared_runtime_kwargs,
            }
            prompt_vars = {**run_config.prompt_vars, "output_dir": output_dir}
            # Refine the prompt with the connected task's own capabilities
            # before any render, so prompt and toolkit describe one tool set.
            if robot_spec.prepare_prompt_vars is not None:
                prompt_vars = {
                    **prompt_vars,
                    **robot_spec.prepare_prompt_vars(
                        task_args, run_config, runtime_kwargs
                    ),
                }
            session_message = robot_spec.prompts.render("user", variables=prompt_vars)
            sessions = max(
                1,
                int(getattr(task_args, "explore_sessions", 1) or 1),
            )
            if not getattr(task_args, "explore", False):
                sessions = 1
            if not state.task_replacement_requested:
                state.emit(RunStartedEvent())
            for session_number in range(1, sessions + 1):
                if (
                    state.task_replacement_requested
                    or state.task_finalization_cancelled
                ):
                    break
                end_planner_task(
                    task_state,
                    result,
                    finish_result=finish_result,
                    environment_success=environment_success,
                    exception=None,
                )
                task_state, result = None, None
                agent_error = None
                environment_success, environment_metrics = None, {}
                stop_info, stop_reason = None, None
                stats = {
                    key: value
                    for key, value in stats.items()
                    if key not in ("stop_info", "stop_reason")
                }
                if session_number > 1:
                    logger.info(
                        "=== handing off to agent %d/%d ===",
                        session_number,
                        sessions,
                    )
                    session_message = _handoff_message(
                        output_dir,
                        session_number,
                        sessions,
                        robot_name=args.robot_name,
                    )
                state_output_dir = output_dir
                if getattr(task_args, "explore", False):
                    state_output_dir = (
                        output_dir / "sessions" / f"session_{session_number:03d}"
                    )
                    state.begin_planner_session(
                        video_path=state_output_dir / "episode.mp4",
                    )
                if robot_spec.supports_exploration:
                    operator_kwargs = {}
                    if human_interactive_run:
                        from rpent.tools.human_in_the_loop import HumanInTheLoopInput

                        state.operator_exploration = bool(task_args.explore)
                        state.operator = HumanInTheLoopInput(
                            interactive=True, on_change=state.operator_changed
                        )
                        operator_kwargs["operator_input"] = state.operator
                    toolkit = get_toolkit(
                        args.robot_name,
                        runtime_kwargs=runtime_kwargs,
                        dashboard_events=state,
                        config=run_config,
                        mode="exploration" if task_args.explore else "evaluation",
                        attempts_per_session=getattr(
                            task_args, "explore_attempts_per_session", 0
                        ),
                        state_output_dir=state_output_dir,
                        **operator_kwargs,
                    )
                else:
                    toolkit = get_toolkit(
                        args.robot_name,
                        runtime_kwargs=runtime_kwargs,
                        dashboard_events=state,
                        config=run_config,
                    )
                solved = False
                state.bind_toolkit(toolkit)
                memory_manager = toolkit.memory
                task_state = None
                result = None
                finish_result = None
                environment_success = None
                try:
                    if task_args.record_trajectory and task_args.planner != "flash":
                        task_state = start_planner_task(
                            toolkit.state,
                            instruction=session_message,
                            config=task_config_snapshot(
                                snapshot_args(task_args), run_config
                            ),
                        )
                    layout_resolver = getattr(
                        robot_spec.prompts, "stateless_full_feedback_layout", None
                    )
                    full_feedback_layout = (
                        layout_resolver(prompt_vars)
                        if callable(layout_resolver)
                        else None
                    )
                    planner = build_planner(
                        task_args.planner,
                        output_dir=output_dir,
                        recipe_tag=recipe_tag,
                        robot_name=args.robot_name,
                        base_url=args.base_url,
                        model=task_args.model,
                        subagent=task_args.subagent,
                        memory_dir=run_config.prompt_vars.get("memory_dir"),
                        use_memory=run_config.use_memory,
                        max_tokens=args.max_tokens,
                        planner_timeout_s=args.planner_timeout_s,
                        reasoning_effort=args.reasoning_effort,
                        codex_sandbox=args.codex_sandbox,
                        claude_code_max_budget_usd=args.claude_code_max_budget_usd,
                        dashboard_events=state,
                        no_images=args.no_images,
                        stateless_backend=getattr(
                            task_args, "stateless_backend", "codex"
                        ),
                        max_cells=getattr(task_args, "max_cells", 120),
                        max_input_tokens=getattr(
                            task_args, "max_input_tokens", 300_000
                        ),
                        stateless_tool_choice=getattr(
                            task_args, "stateless_tool_choice", None
                        ),
                        turn_retries=getattr(task_args, "planner_turn_retries", 3),
                        capacity_fast_retries=getattr(
                            task_args, "planner_capacity_retries", None
                        ),
                        turn_retry_backoff_s=getattr(
                            task_args, "planner_turn_retry_backoff_s", 30.0
                        ),
                        turn_retry_max_backoff_s=getattr(
                            task_args, "planner_turn_retry_max_backoff_s", 240.0
                        ),
                        wall_timeout_s=getattr(
                            task_args, "planner_wall_timeout_s", None
                        ),
                        codex_stream_max_retries=getattr(
                            task_args, "codex_stream_max_retries", 0
                        ),
                        model_overrides=build_model_overrides(task_args),
                        full_feedback_layout=full_feedback_layout,
                        working_memory_mode=getattr(
                            task_args, "working_memory_mode", None
                        ),
                        working_memory_soft_cells=getattr(
                            task_args, "working_memory_soft_cells", None
                        ),
                        working_memory_hard_cells=getattr(
                            task_args, "working_memory_hard_cells", None
                        ),
                        working_memory_profile=robot_spec.working_memory,
                    )
                    session_prompt_vars = {
                        **prompt_vars,
                        "session_number": session_number,
                        "session_max": sessions,
                    }
                    with planner_policy(
                        toolkit, task_args, Path(state_output_dir), session_prompt_vars
                    ) as (planner_tools, policy_prompt_vars):
                        system_prompt = robot_spec.prompts.render(
                            "system", variables=policy_prompt_vars
                        )
                        result = planner.solve(
                            system_prompt=system_prompt,
                            user_message=session_message,
                            toolkit=planner_tools,
                            max_turns=args.max_turns,
                            dashboard_interaction=state,
                        )
                    finish_result = result.finish_result
                    messages += result.messages
                    stats = result.stats
                    stop_info = getattr(result, "stop_info", None)
                    stop_reason = getattr(result, "stop_reason", None)
                    agent_error = result.error
                    if human_interactive_run and toolkit.direct_verdict_requested:
                        finish_result = toolkit.finalize_direct_verdict()
                        if agent_error:
                            stats["planner_error_at_operator_verdict"] = agent_error
                    if robot_spec.supports_exploration:
                        raw = toolkit.solved()
                        environment_success = None if raw is None else bool(raw)
                        solved = bool(environment_success)
                        if (
                            getattr(task_args, "policy_mode", "tools") == "tools"
                            and solved
                        ):
                            recipe_path = (
                                toolkit.write_recipe(recipe_tag) or recipe_path
                            )
                finally:
                    active_exception = sys.exc_info()[1]
                    if isinstance(active_exception, Exception):
                        record_failure(active_exception)
                    try:
                        state.unbind_toolkit(toolkit)
                    except Exception as exc:
                        record_failure(exc, cleanup=True)
                    else:
                        if robot_spec.finalize_run is not None:
                            try:
                                raw = toolkit.solved()
                                environment_success = None if raw is None else bool(raw)
                                solved = bool(environment_success)
                                environment_metrics = toolkit.evaluation_metrics(
                                    success=environment_success
                                )
                            except Exception as exc:
                                record_failure(exc)
                    try:
                        toolkit.close()
                    except Exception as exc:
                        record_failure(exc, cleanup=True)
                if task_exception is not None:
                    break
                if (
                    solved
                    or state.task_replacement_requested
                    or (finish_result or {}).get("operator_finished")
                ):
                    break
                handoff = exploration_handoff(result)
                if handoff == "stop":
                    break
                if handoff == "recover" and session_number < sessions:
                    logger.warning(
                        "session %d/%d ended with %s; continuing with a fresh handoff",
                        session_number,
                        sessions,
                        agent_error
                        or (stop_info or {}).get("reason")
                        or stop_reason
                        or "unknown",
                    )
    except KeyboardInterrupt:
        state.request_shutdown()
        logger.info("Dashboard interrupted by operator.")
    except Exception as exc:
        logger.error("EXCEPTION in Dashboard TaskRun %04d: %s", claimed.number, exc)
        record_failure(exc)
    finally:
        if human_interactive_run and state.operator is not None:
            state.operator.close()
            state.operator = None
        if recipe_path:
            logger.info("recipe: %s", recipe_path)
        elif getattr(task_args, "policy_mode", "tools") == "tools":
            logger.info("recipe: not written (cell unsolved)")
        for daemon in reversed(task_daemons):
            try:
                daemon.stop()
            except Exception as exc:
                record_failure(exc, cleanup=True)

        transcript_path = output_dir / f"transcript_{run_config.recipe_tag}.json"
        record = {
            **run_config.task_desc,
            "model": task_args.model,
            "policy_mode": getattr(task_args, "policy_mode", "tools"),
            "code_timeout_s": getattr(task_args, "code_timeout_s", None),
            "code_max_calls": getattr(task_args, "code_max_calls", None),
            "elapsed_s": round(time.time() - started, 1),
            "finish": finish_result,
            "environment_success": environment_success,
            "stats": stats,
            "messages": _serialize_messages(messages),
        }
        try:
            with open(transcript_path, "a") as transcript_file:
                json.dump(record, transcript_file, indent=2, default=str)
        except Exception as exc:
            logger.warning(
                "failed to write TaskRun transcript %s: %s", transcript_path, exc
            )
        init_output_dir(session_root, verbose=args.verbose)

    if state.session_state == "fatal":
        record_failure(
            RuntimeError(state.snapshot()["error"] or "Dashboard Session failed")
        )
    elif state.operator_verdict == "abort":
        cancelled_reason = "operator"
    elif state.operator_verdict not in ("success", "failure"):
        if state.task_replacement_requested:
            cancelled_reason = "task_replaced"
        elif state.task_finalization_cancelled:
            cancelled_reason = "operator"
    capture_result = (
        PlannerResult(
            error=agent_error, stop_info=stop_info, stop_reason=stop_reason, stats=stats
        )
        if result is not None or agent_error is not None
        else None
    )
    end_planner_task(
        task_state,
        capture_result,
        finish_result=finish_result,
        environment_success=environment_success,
        exception=task_exception,
        cancelled_reason=cancelled_reason,
    )

    outcome = resolve_stop_info(
        stop_info,
        reason=stop_reason,
        stats=stats,
        error=agent_error,
        finish_result=finish_result,
        cancelled_reason=cancelled_reason,
    )
    category = outcome["category"]
    if (
        getattr(task_args, "policy_mode", "tools") == "tools"
        and getattr(task_args, "explore", False)
        and getattr(task_args, "auto_merge_memory", False)
        and not agent_error
        and category not in ("error", "cancelled")
        and not state.task_finalization_cancelled
        and memory_manager is not None
    ):
        try:
            merge_result = memory_manager.merge_memory(
                cell_tag=run_config.recipe_tag,
                run_state_dir=run_config.output_dir,
                solved=solved,
            )
            if merge_result:
                logger.info("run finalized: %s", merge_result)
        except Exception as exc:
            warning = f"memory finalization failed: {type(exc).__name__}: {exc}"
            logger.warning("%s", warning)
            state.report_task_warning(warning)

    task_error = agent_error
    if category == "error" and not task_error:
        task_error = f"Planner stopped: {outcome['reason']}"
    elif category == "cancelled" or (
        category == "finish" and (finish_result or {}).get("operator_finished")
    ):
        task_error = None

    if robot_spec.finalize_run is not None:
        try:
            robot_spec.finalize_run(
                RunFinalizationContext(
                    output_dir=Path(output_dir),
                    robot_name=robot_spec.name,
                    task_desc=dict(run_config.task_desc),
                    environment_success=environment_success,
                    environment_metrics=environment_metrics,
                    agent_error=agent_error,
                    elapsed_s=time.time() - started,
                    planner=task_args.planner,
                    model=task_args.model,
                    reasoning_effort=args.reasoning_effort,
                    max_turns=args.max_turns,
                    planner_timeout_s=args.planner_timeout_s,
                    finish_result=dict(finish_result)
                    if finish_result is not None
                    else None,
                    stats=dict(stats),
                    stop_info=stop_info,
                    stop_reason=stop_reason,
                    cancelled_reason=cancelled_reason,
                )
            )
        except Exception as exc:
            finalization_error = (
                f"result finalization failed: {type(exc).__name__}: {exc}"
            )
            logger.warning("%s", finalization_error)
            previous_error = task_error or agent_error
            task_error = (
                f"{previous_error}; {finalization_error}"
                if previous_error
                else finalization_error
            )
    if category == "cancelled" and not cancelled_reason and not task_error:
        raise DashboardTaskCancelled(outcome["reason"])
    return task_error
