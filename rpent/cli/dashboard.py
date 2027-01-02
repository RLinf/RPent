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
import shlex
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.cli.policy import (
    configure_policy,
    resolve_policy_options,
)
from rpent.cli.runner import (
    SessionHooks,
    TaskRunState,
    execute_task_sessions,
    finalize_task_run,
    stop_daemons,
    with_shared_mcp_servers,
)
from rpent.dashboard.session import DashboardSessionController, DashboardTaskCancelled
from rpent.memory import MemoryManager
from rpent.robots.runtime import close_runtime_clients, select_runtime_components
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
        args.policy_mode == "tools"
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
    resolved_policy = resolve_policy_options(task_args, robot_spec)
    task_args.output_dir = str(claimed.output_dir)
    run_config = with_shared_mcp_servers(
        robot_spec.parse_config(task_args),
        vars(task_args).get("shared_mcp_servers", ()),
    )
    run_config = configure_policy(run_config, task_args, policy=resolved_policy)
    from rpent.memory.loading import prepare_run_memory

    if task_args.policy_mode == "tools":
        prepare_run_memory(task_args, robot_spec, run_config)
    output_dir = init_output_dir(run_config.output_dir, verbose=args.verbose)

    task_daemons: list[ProcessDaemon] = []
    task_runtime_kwargs: dict[str, Any] = {}
    started = time.time()
    run_state = TaskRunState()

    def _prepare_operator_input() -> Any:
        if not human_interactive_run:
            return None
        from rpent.tools.human_in_the_loop import HumanInTheLoopInput

        state.operator_exploration = bool(task_args.explore)
        state.operator = HumanInTheLoopInput(
            interactive=True,
            on_change=state.operator_changed,
        )
        return state.operator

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
            execute_task_sessions(
                run_state=run_state,
                args=task_args,
                robot_spec=robot_spec,
                run_config=run_config,
                resolved_policy=resolved_policy,
                output_dir=Path(output_dir),
                prompt_vars=prompt_vars,
                initial_user_message=session_message,
                runtime_kwargs=runtime_kwargs,
                dashboard_events=state,
                dashboard_interaction=state,
                hooks=SessionHooks(
                    should_stop=lambda: (
                        state.task_replacement_requested
                        or state.task_finalization_cancelled
                    ),
                    on_session_start=lambda state_output_dir: (
                        state.begin_planner_session(
                            video_path=state_output_dir / "episode.mp4",
                        )
                    ),
                    prepare_operator_input=_prepare_operator_input,
                    on_toolkit_ready=state.bind_toolkit,
                    release_toolkit=state.unbind_toolkit,
                ),
            )
    except KeyboardInterrupt:
        state.request_shutdown()
        logger.info("Dashboard interrupted by operator.")
    except Exception as exc:
        logger.error("EXCEPTION in Dashboard TaskRun %04d: %s", claimed.number, exc)
        run_state.record_failure(exc)
    finally:
        if human_interactive_run and state.operator is not None:
            state.operator.close()
            state.operator = None
        if run_state.recipe_path:
            logger.info("recipe: %s", run_state.recipe_path)
        elif task_args.policy_mode == "tools":
            logger.info("recipe: not written (cell unsolved)")
        for err in close_runtime_clients(task_runtime_kwargs):
            run_state.record_failure(RuntimeError(err), cleanup=True)
        stop_daemons(
            task_daemons,
            on_error=lambda exc: run_state.record_failure(exc, cleanup=True),
        )

    if state.session_state == "fatal":
        run_state.record_failure(
            RuntimeError(state.snapshot()["error"] or "Dashboard Session failed")
        )
    elif state.operator_verdict == "abort":
        run_state.cancelled_reason = "operator"
    elif state.operator_verdict not in ("success", "failure"):
        if state.task_replacement_requested:
            run_state.cancelled_reason = "task_replaced"
        elif state.task_finalization_cancelled:
            run_state.cancelled_reason = "operator"

    try:
        finalized = finalize_task_run(
            run_state=run_state,
            args=task_args,
            robot_spec=robot_spec,
            run_config=run_config,
            resolved_policy=resolved_policy,
            output_dir=Path(output_dir),
            started_at=started,
            skip_memory_merge=state.task_finalization_cancelled,
            soft_transcript_error=True,
            on_memory_warning=lambda warning: state.report_task_warning(warning),
        )
    finally:
        init_output_dir(session_root, verbose=args.verbose)

    if (
        finalized.category == "cancelled"
        and not run_state.cancelled_reason
        and not finalized.task_error
    ):
        raise DashboardTaskCancelled(finalized.outcome["reason"])
    return finalized.task_error
