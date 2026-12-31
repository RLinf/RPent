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
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.cli.policy import (
    ResolvedPolicyConfig,
    configure_policy,
    planner_policy,
    resolve_policy_options,
)
from rpent.cli.runner import (
    ExplorationOptions,
    TaskRunOutcome,
    build_robot_session,
    finalize_run_result,
    handoff_message,
    merge_exploration_memory,
    resolve_task_outcome,
    run_bound_session,
    with_shared_mcp_servers,
    write_transcript,
)
from rpent.dashboard.events import RunStartedEvent
from rpent.dashboard.session import DashboardSessionController, DashboardTaskCancelled
from rpent.memory import MemoryManager
from rpent.planner.base import build_planner, exploration_handoff
from rpent.robots import open_robot_session
from rpent.robots.runtime import open_robot_runtime, select_runtime_components
from rpent.utils.config import get_memory_dir
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.teardown import GracefulTermination, merge_interrupt, sigterm_guard

if TYPE_CHECKING:
    from rpent.dashboard.state import ClaimedTask, DashboardState
    from rpent.planner.base import Planner
    from rpent.robots.robot_spec import RobotSpec, RunConfig
    from rpent.robots.session import RobotSession
    from rpent.tools.human_in_the_loop import HumanInTheLoopInput
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.mcp_servers import McpServerSpec

logger = get_logger("agent")


def _build_dashboard_planner(
    task_args: argparse.Namespace,
    *,
    robot_spec: RobotSpec,
    run_config: RunConfig,
    resolved_policy: ResolvedPolicyConfig,
    state: DashboardState,
    prompt_vars: Mapping[str, Any],
    output_dir: Path,
) -> Planner:
    """Build a fresh planner instance for one Dashboard session."""
    return build_planner(
        task_args.planner,
        output_dir=output_dir,
        recipe_tag=run_config.recipe_tag,
        robot_name=robot_spec.name,
        base_url=task_args.base_url,
        model=task_args.model,
        memory_dir=prompt_vars.get("memory_dir"),
        use_memory=run_config.use_memory,
        max_tokens=task_args.max_tokens,
        context_window=task_args.context_window,
        planner_timeout_s=task_args.planner_timeout_s,
        reasoning_effort=resolved_policy.reasoning_effort,
        codex_sandbox=resolved_policy.codex_sandbox,
        claude_code_max_budget_usd=task_args.claude_code_max_budget_usd,
        dashboard_events=state,
        no_images=task_args.no_images,
        context_strategy=resolved_policy.context_strategy,
        strategy=resolved_policy.strategy,
    )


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


def _run_dashboard_sessions(
    *,
    task_args: argparse.Namespace,
    robot_spec: RobotSpec,
    run_config: RunConfig,
    resolved_policy: ResolvedPolicyConfig,
    state: DashboardState,
    runtime_kwargs: Mapping[str, Any],
    prompt_vars: Mapping[str, Any],
    output_dir: Path,
    initial_message: str,
    explore_opts: ExplorationOptions,
    human_interactive_run: bool,
    outcome: TaskRunOutcome,
) -> None:
    """Execute one or more sequential Dashboard planner sessions with LIFO teardown."""
    if state.task_replacement_requested or state.task_finalization_cancelled:
        return

    session_message = initial_message
    try:
        if not state.task_replacement_requested:
            state.emit(RunStartedEvent())

        for session_number in range(1, explore_opts.sessions + 1):
            if state.task_replacement_requested or state.task_finalization_cancelled:
                break
            outcome.reset_for_session()
            if session_number > 1:
                logger.info(
                    "=== handing off to agent %d/%d ===",
                    session_number,
                    explore_opts.sessions,
                )
                session_message = handoff_message(
                    output_dir,
                    session_number,
                    explore_opts.sessions,
                    robot_name=robot_spec.name,
                    get_robot_spec_fn=lambda _: robot_spec,
                )
            planner = _build_dashboard_planner(
                task_args,
                robot_spec=robot_spec,
                run_config=run_config,
                resolved_policy=resolved_policy,
                state=state,
                prompt_vars=prompt_vars,
                output_dir=output_dir,
            )
            session_prompt_vars = (
                {
                    **prompt_vars,
                    "session_number": session_number,
                    "session_max": explore_opts.sessions,
                }
                if (session_number > 1 or explore_opts.explore)
                else dict(prompt_vars)
            )
            state_output_dir = (
                output_dir / "sessions" / f"session_{session_number:03d}"
                if explore_opts.explore
                else output_dir
            )
            if explore_opts.explore:
                state.begin_planner_session(
                    video_path=state_output_dir / "episode.mp4",
                )

            operator: HumanInTheLoopInput | None = None
            session: RobotSession | None = None
            handed_off = False
            try:
                if human_interactive_run:
                    from rpent.tools.human_in_the_loop import HumanInTheLoopInput

                    operator = HumanInTheLoopInput(
                        interactive=True,
                        on_change=state.operator_changed,
                    )
                session = build_robot_session(
                    open_robot_session_fn=open_robot_session,
                    robot_name=robot_spec.name,
                    robot_spec=robot_spec,
                    runtime_kwargs=runtime_kwargs,
                    dashboard_events=state,
                    run_config=run_config,
                    state_output_dir=state_output_dir,
                    explore=explore_opts.explore,
                    attempts_per_session=explore_opts.attempts_per_session,
                    operator=operator,
                )
                toolkit = session.toolkit
                outcome.memory_manager = toolkit.memory
                bind_cm = _bind_dashboard_session(
                    state,
                    toolkit,
                    operator=operator,
                    operator_exploration=bool(
                        explore_opts.explore and operator is not None
                    ),
                )
                session_output_path = Path(state_output_dir)

                def _policy_cm_factory() -> Any:
                    return planner_policy(
                        toolkit,
                        task_args,
                        session_output_path,
                        session_prompt_vars,
                        policy=resolved_policy,
                    )

                handed_off = True
                interrupt = run_bound_session(
                    args=task_args,
                    robot_spec=robot_spec,
                    run_config=run_config,
                    resolved_policy=resolved_policy,
                    session=session,
                    planner=planner,
                    session_message=session_message,
                    outcome=outcome,
                    bind_cm=bind_cm,
                    policy_cm_factory=_policy_cm_factory,
                    dashboard_interaction=state,
                )
            except BaseException as exc:
                if not handed_off:
                    primary_exc: BaseException = exc
                    try:
                        if session is not None:
                            session.__exit__(type(exc), exc, exc.__traceback__)
                    except BaseException as session_exc:
                        preferred = merge_interrupt(primary_exc, session_exc)
                        if preferred is not None and preferred is not primary_exc:
                            primary_exc = preferred
                        else:
                            logger.warning(
                                "Suppressed %s from session cleanup because %s is already active",
                                type(session_exc).__name__,
                                type(primary_exc).__name__,
                            )
                    finally:
                        if operator is not None:
                            try:
                                operator.close()
                            except Exception:
                                logger.warning(
                                    "Failed to close operator during pre-handoff cleanup",
                                    exc_info=True,
                                )
                            except BaseException as op_exc:
                                preferred = merge_interrupt(primary_exc, op_exc)
                                if (
                                    preferred is not None
                                    and preferred is not primary_exc
                                ):
                                    primary_exc = preferred
                                else:
                                    logger.warning(
                                        "Suppressed %s from operator.close() because %s is already active",
                                        type(op_exc).__name__,
                                        type(primary_exc).__name__,
                                    )
                    if primary_exc is not exc:
                        raise primary_exc from None
                raise

            if interrupt is not None:
                if isinstance(interrupt, GracefulTermination):
                    outcome.record_signal(interrupt.signum)
                    state.request_shutdown()
                    logger.info(
                        "Dashboard received signal %d; shutting down gracefully.",
                        interrupt.signum,
                    )
                else:
                    outcome.cancelled_reason = "operator"
                    state.request_shutdown()
                    logger.info("Dashboard interrupted by operator.")
                break

            if outcome.task_exception is not None or outcome.solved:
                break
            if state.task_replacement_requested or (
                outcome.finish_result is not None
                and outcome.finish_result.get("operator_finished")
            ):
                break
            handoff = exploration_handoff(outcome.result)
            if handoff == "stop":
                break
            if handoff == "recover" and session_number < explore_opts.sessions:
                logger.warning(
                    "session %d/%d ended with %s; continuing with a fresh handoff",
                    session_number,
                    explore_opts.sessions,
                    outcome.agent_error
                    or (outcome.stop_info or {}).get("reason")
                    or outcome.stop_reason
                    or "unknown",
                )
    except GracefulTermination as exc:
        outcome.record_signal(exc.signum)
        state.request_shutdown()
        logger.info(
            "Dashboard received signal %d; shutting down gracefully.", exc.signum
        )
    except KeyboardInterrupt:
        outcome.cancelled_reason = "operator"
        state.request_shutdown()
        logger.info("Dashboard interrupted by operator.")
    except Exception as exc:
        outcome.record_failure(exc)
        logger.error("EXCEPTION in agent loop: %s", outcome.agent_error)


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
    received_signal: int | None = None
    with sigterm_guard() as received_signals:
        try:
            with dashboard_server:
                dashboard_url = dashboard_server.start()
                logger.info("Dashboard: %s", dashboard_url)

                # Shared robot services may validate memory before a task is claimed.
                # Robots with a preparation hook select memory at each task boundary instead.
                if (
                    args.policy_mode == "tools"
                    and robot_spec.prepare_memory is None
                    and not args.explore
                    and (args.memory_profile or "hf") == "hf"
                ):
                    if args.memory_repo is not None:
                        from rpent.memory.source import prepare_explicit_source

                        # Mutates args.memory_dir so shared runtime startup and existing
                        # dashboard contracts observe the prepared explicit source path.
                        args.memory_dir = str(
                            prepare_explicit_source(args.memory_repo, robot_spec.name)
                        )
                    else:
                        MemoryManager(get_memory_dir(robot_spec.name)).sync(
                            remote_repo=robot_spec.memory_repo_id,
                        )

                controller = DashboardSessionController(
                    state=state,
                    start_shared=lambda: open_robot_runtime(
                        robot_spec,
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
        except GracefulTermination as exc:
            received_signal = exc.signum
            state.request_shutdown()
            logger.info(
                "Dashboard received signal %d; shutting down gracefully.", exc.signum
            )
        except KeyboardInterrupt:
            state.request_shutdown()
    if received_signal is not None:
        return 128 + received_signal
    if received_signals:
        return 128 + received_signals[-1]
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
    explore_opts = ExplorationOptions.from_args(task_args)
    resolved_policy = resolve_policy_options(task_args, robot_spec)
    task_args.output_dir = str(claimed.output_dir)
    run_config = with_shared_mcp_servers(
        robot_spec.parse_config(task_args),
        shared_mcp_servers,
    )
    run_config = configure_policy(run_config, task_args, policy=resolved_policy)
    from rpent.memory.loading import prepare_run_memory

    if task_args.policy_mode == "tools":
        prepare_run_memory(task_args, robot_spec, run_config)
    output_dir = Path(init_output_dir(run_config.output_dir, verbose=args.verbose))

    outcome = TaskRunOutcome()
    started = time.time()
    task_runtime = None
    try:
        try:
            with open_robot_runtime(
                robot_spec, task_args, output_dir, state, unique_components
            ) as task_runtime:
                if not state.task_replacement_requested:
                    runtime_kwargs = {
                        **task_runtime.resources,
                        **shared_runtime_kwargs,
                    }
                    prompt_vars = {**run_config.prompt_vars, "output_dir": output_dir}
                    if robot_spec.prepare_prompt_vars is not None:
                        prompt_vars = {
                            **prompt_vars,
                            **robot_spec.prepare_prompt_vars(
                                task_args, run_config, runtime_kwargs
                            ),
                        }
                    initial_message = robot_spec.prompts.render(
                        "user", variables=prompt_vars
                    )
                    _run_dashboard_sessions(
                        task_args=task_args,
                        robot_spec=robot_spec,
                        run_config=run_config,
                        resolved_policy=resolved_policy,
                        state=state,
                        runtime_kwargs=runtime_kwargs,
                        prompt_vars=prompt_vars,
                        output_dir=output_dir,
                        initial_message=initial_message,
                        explore_opts=explore_opts,
                        human_interactive_run=human_interactive_run,
                        outcome=outcome,
                    )
        except GracefulTermination as exc:
            outcome.record_signal(exc.signum)
            state.request_shutdown()
            logger.info(
                "Dashboard received signal %d; shutting down gracefully.", exc.signum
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
            outcome.record_runtime_errors(task_runtime)
        if outcome.recipe_path:
            logger.info("recipe: %s", outcome.recipe_path)
        elif task_args.policy_mode == "tools":
            logger.info("recipe: not written (cell unsolved)")
        try:
            write_transcript(
                output_dir=output_dir,
                run_config=run_config,
                args=task_args,
                resolved_policy=resolved_policy,
                elapsed_s=time.time() - started,
                outcome=outcome,
                logger=logger,
            )
        except GracefulTermination as exc:
            outcome.record_signal(exc.signum)
            state.request_shutdown()
            raise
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

    outcome.end_capture()
    stop_outcome = resolve_task_outcome(outcome)
    category = stop_outcome["category"]
    merge_err = merge_exploration_memory(
        explore=explore_opts.explore,
        auto_merge_memory=explore_opts.auto_merge_memory,
        run_config=run_config,
        outcome=outcome,
        stop_outcome=stop_outcome,
        logger=logger,
        cancelled=state.task_finalization_cancelled,
    )
    if merge_err is not None:
        state.report_task_warning(merge_err)

    task_error = outcome.agent_error
    if category == "error" and not task_error:
        task_error = f"Planner stopped: {stop_outcome['reason']}"
    elif category == "cancelled" or (
        category == "finish"
        and outcome.finish_result is not None
        and outcome.finish_result.get("operator_finished")
    ):
        task_error = None

    _, finalization_failed = finalize_run_result(
        robot_spec=robot_spec,
        output_dir=output_dir,
        run_config=run_config,
        args=task_args,
        resolved_policy=resolved_policy,
        elapsed_s=time.time() - started,
        outcome=outcome,
        logger=logger,
    )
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
