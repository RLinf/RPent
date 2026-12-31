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
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.cli.policy import configure_policy, resolve_policy_options
from rpent.cli.runner import (
    TaskRunContext,
    finalize_task_run,
    run_task_sessions,
    with_shared_mcp_servers,
    write_transcript,
)
from rpent.dashboard.session import DashboardSessionController, DashboardTaskCancelled
from rpent.memory import MemoryManager
from rpent.planner.base import build_planner
from rpent.robots import open_robot_session
from rpent.robots.runtime import open_robot_runtime, select_runtime_components
from rpent.utils.config import get_memory_dir
from rpent.utils.logging import get_logger, init_output_dir

if TYPE_CHECKING:
    from rpent.dashboard.state import ClaimedTask, DashboardState
    from rpent.robots.robot_spec import RobotSpec
    from rpent.tools.human_in_the_loop import HumanInTheLoopInput
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.mcp_servers import McpServerSpec

logger = get_logger("agent")


@contextmanager
def _bind_dashboard_session(
    state: DashboardState,
    toolkit: Toolkit,
    *,
    operator: HumanInTheLoopInput | None,
    operator_exploration: bool,
) -> Iterator[None]:
    """Bind dashboard state to ``toolkit`` and scope ``operator_exploration``."""
    with state.bind_session(toolkit, operator=operator):
        state.operator_exploration = operator_exploration
        try:
            yield
        finally:
            state.operator_exploration = False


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
        c["name"] for c in runtime_components if c["scope"] == "shared"
    }
    unique_components = {
        c["name"] for c in runtime_components if c["scope"] == "unique"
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

    session_root = (
        get_repo_root()
        / "logs"
        / f"{datetime.now().strftime('%Y%m%d-%H:%M:%S')}_dashboard_session"
        if args.output_dir is None
        else Path(args.output_dir)
    )
    session_root = init_output_dir(session_root, verbose=args.verbose)
    logger.info("physical agent cmd: %s", shlex.join([sys.executable, *sys.argv]))

    state = DashboardState(output_dir=session_root, dashboard_spec=dashboard_spec)
    dashboard_server = DashboardServer(
        host=args.dashboard_host,
        port=args.dashboard_port,
        language=args.dashboard_language,
        state=state,
        planner=args.planner,
        model=args.model,
        base_url=args.base_url,
    )
    try:
        with dashboard_server:
            dashboard_url = dashboard_server.start()
            logger.info("Dashboard: %s", dashboard_url)
            if (
                args.policy_mode == "tools"
                and robot_spec.prepare_memory is None
                and not args.explore
                and (args.memory_profile or "hf") == "hf"
            ):
                if args.memory_repo is not None:
                    from rpent.memory.source import prepare_explicit_source

                    args.memory_dir = str(
                        prepare_explicit_source(args.memory_repo, robot_spec.name)
                    )
                else:
                    MemoryManager(get_memory_dir(robot_spec.name)).sync(
                        remote_repo=robot_spec.memory_repo_id
                    )

            controller = DashboardSessionController(
                state=state,
                start_shared=lambda: open_robot_runtime(
                    robot_spec,
                    args,
                    session_root,
                    state,
                    components=shared_components,
                ),
                run_task=lambda claimed, shared: _run_dashboard_task(
                    args=args,
                    robot_spec=robot_spec,
                    state=state,
                    claimed=claimed,
                    shared_runtime_kwargs=shared,
                    unique_components=unique_components,
                    session_root=session_root,
                    shared_mcp_servers=getattr(args, "shared_mcp_servers", ()),
                ),
            )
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
    shared_mcp_servers: tuple[McpServerSpec, ...] = (),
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
    run_config = configure_policy(
        with_shared_mcp_servers(robot_spec.parse_config(task_args), shared_mcp_servers),
        task_args,
        policy=resolved_policy,
    )
    from rpent.memory.loading import prepare_run_memory

    if task_args.policy_mode == "tools":
        prepare_run_memory(task_args, robot_spec, run_config)
    output_dir = Path(init_output_dir(run_config.output_dir, verbose=args.verbose))
    ctx = TaskRunContext(
        task_args, robot_spec, run_config, resolved_policy, output_dir, state, logger
    )
    outcome = ctx.outcome

    def _make_operator() -> HumanInTheLoopInput:
        from rpent.tools.human_in_the_loop import HumanInTheLoopInput

        return HumanInTheLoopInput(interactive=True, on_change=state.operator_changed)

    started = time.time()
    task_runtime = None
    try:
        try:
            with open_robot_runtime(
                robot_spec,
                task_args,
                output_dir,
                state,
                components=unique_components,
            ) as task_runtime:
                if not state.task_replacement_requested:
                    runtime_kwargs = {**task_runtime.resources, **shared_runtime_kwargs}
                    prompt_vars = {**run_config.prompt_vars, "output_dir": output_dir}
                    if robot_spec.prepare_prompt_vars is not None:
                        prompt_vars = {
                            **prompt_vars,
                            **robot_spec.prepare_prompt_vars(
                                task_args, run_config, runtime_kwargs
                            ),
                        }
                    run_task_sessions(
                        ctx,
                        runtime_kwargs=runtime_kwargs,
                        prompt_vars=prompt_vars,
                        initial_message=robot_spec.prompts.render(
                            "user", variables=prompt_vars
                        ),
                        open_robot_session_fn=open_robot_session,
                        build_planner_fn=build_planner,
                        bind_cm_factory=lambda tk, op, op_exp: _bind_dashboard_session(
                            state, tk, operator=op, operator_exploration=op_exp
                        ),
                        get_robot_spec_fn=lambda _: robot_spec,
                        operator_factory=_make_operator
                        if human_interactive_run
                        else None,
                        dashboard_interaction=state,
                        on_session_start=lambda d: state.begin_planner_session(
                            video_path=d / "episode.mp4"
                        ),
                        on_interrupt=state.request_shutdown,
                        should_stop=lambda: (
                            state.task_replacement_requested
                            or state.task_finalization_cancelled
                        ),
                    )
        except KeyboardInterrupt:
            outcome.cancelled_reason = "operator"
            state.request_shutdown()
            logger.info("Dashboard interrupted by operator.")
        except Exception as exc:
            logger.error("EXCEPTION in Dashboard TaskRun %04d: %s", claimed.number, exc)
            outcome.record_failure(exc)
    finally:
        if task_runtime is not None:
            outcome.record_cleanup_errors(task_runtime.cleanup_errors)
        if outcome.recipe_path:
            logger.info("recipe: %s", outcome.recipe_path)
        elif task_args.policy_mode == "tools":
            logger.info("recipe: not written (cell unsolved)")
        try:
            write_transcript(ctx, elapsed_s=time.time() - started)
        finally:
            init_output_dir(session_root, verbose=args.verbose)

    if state.session_state == "fatal":
        outcome.record_failure(
            RuntimeError(state.snapshot()["error"] or "Dashboard Session failed")
        )
    elif state.operator_verdict == "abort":
        outcome.cancelled_reason = "operator"
    elif outcome.cancelled_reason is None and state.operator_verdict not in (
        "success",
        "failure",
    ):
        if state.task_replacement_requested:
            outcome.cancelled_reason = "task_replaced"
        elif state.task_finalization_cancelled:
            outcome.cancelled_reason = "operator"

    stop_outcome, merge_err, _, finalization_failed = finalize_task_run(
        ctx,
        elapsed_s=time.time() - started,
        cancelled=state.task_finalization_cancelled,
    )
    if merge_err is not None:
        state.report_task_warning(merge_err)
    category = stop_outcome["category"]
    task_error = outcome.agent_error
    if category == "error" and not task_error:
        task_error = f"Planner stopped: {stop_outcome['reason']}"
    elif category == "cancelled" or (
        category == "finish"
        and outcome.finish_result is not None
        and outcome.finish_result.get("operator_finished")
    ):
        task_error = None
    if finalization_failed:
        task_error = outcome.agent_error
    if (
        category == "cancelled"
        and not task_error
        and (
            not outcome.cancelled_reason
            or not (
                state.task_finalization_cancelled or state.task_replacement_requested
            )
        )
    ):
        raise DashboardTaskCancelled(outcome.cancelled_reason or stop_outcome["reason"])
    return task_error
