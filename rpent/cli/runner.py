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

"""Shared task-session runner and finalizer for the CLI and Dashboard.

Both ``rpent/cli/main.py`` (one-shot CLI runs) and ``rpent/cli/dashboard.py``
(long-lived Dashboard TaskRuns) execute the same multi-session planner loop,
toolkit lifecycle, atomic transcript persistence, result finalization, and
memory merge order through this module.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.cli.policy import ResolvedPolicyConfig, planner_policy
from rpent.dashboard.events import DashboardEventSink, RunStartedEvent
from rpent.evaluation import RunFinalizationContext
from rpent.planner.base import PlannerResult, build_planner, exploration_handoff
from rpent.planner.stop import resolve_stop_info
from rpent.robots import get_toolkit
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.utils.logging import get_logger
from rpent.utils.mcp_servers import McpServerSpec, merge_mcp_servers

if TYPE_CHECKING:
    import queue

    from rpent.dashboard.interaction import DashboardInteractionPort
    from rpent.memory import MemoryManager
    from rpent.utils.daemon import ProcessDaemon

logger = get_logger("agent")


def _strip_images(obj: Any) -> Any:
    """Return a JSON-safe copy of ``obj`` with base64 image payloads omitted."""
    if isinstance(obj, dict):
        if obj.get("type") == "image":
            return {"type": "image", "source": {"_omitted_for_transcript": True}}
        if obj.get("type") == "image_url":
            return {
                "type": "image_url",
                "image_url": {"_omitted_for_transcript": True},
            }
        return {key: _strip_images(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_strip_images(item) for item in obj]
    return obj


def serialize_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip inline image blobs from planner messages without mutating inputs."""
    return [_strip_images(message) for message in messages]


def with_shared_mcp_servers(
    run_config: RunConfig,
    shared_servers: tuple[McpServerSpec, ...],
) -> RunConfig:
    """Merge shared MCP servers into a robot's run config.

    Shared servers apply across every robot, so they are merged after
    ``RobotSpec.parse_config`` and duplicate names are rejected.
    """
    if not shared_servers:
        return run_config
    return replace(
        run_config,
        mcp_servers=merge_mcp_servers(run_config.mcp_servers, shared_servers),
    )


def handoff_message(
    output_dir: Path | str,
    session_number: int,
    session_max: int,
    *,
    is_real_robot: bool,
) -> str:
    """Build the opening user message for an exploration continuation session."""
    attempts_dir = Path(output_dir) / "attempts"
    prior = (
        sorted(p.name for p in attempts_dir.glob("attempt_*_failed.json"))
        if attempts_dir.is_dir()
        else []
    )
    if is_real_robot:
        reset_note = (
            "This is a real-robot continuation: the physical scene is not "
            "automatically reset by toolkit construction. If a restored scene "
            "is required, request operator-mediated scene restoration through "
            "the exposed tools. Wait for the operator to secure held objects "
            "and confirm the scene is safe before the robot resets its posture. "
            "If no such tool is available, stop and ask the operator; do not "
            "substitute a robot-only reset for scene restoration."
        )
    else:
        reset_note = (
            "A fresh toolkit has already restored a clean scene; inspect it "
            "before acting."
        )
    return (
        f"You are agent {session_number} of up to {session_max} on this cell. "
        f"{len(prior)} attempt(s) by earlier agents are archived in "
        f"{attempts_dir}/ ({', '.join(prior) if prior else 'none yet'}), and their "
        "working notes are in the memory inbox under wip/.\n\n"
        "Read every archive and the working notes before acting. Do not repeat "
        f"failed approaches. {reset_note}"
    )


def build_planner_for_run(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    recipe_tag: str,
    robot_name: str,
    memory_dir: Any,
    use_memory: bool,
    resolved_policy: ResolvedPolicyConfig,
    dashboard_events: DashboardEventSink,
    interactive: bool = False,
) -> Any:
    """Construct a planner instance with normalized run and policy options."""
    return build_planner(
        args.planner,
        output_dir=output_dir,
        recipe_tag=recipe_tag,
        robot_name=robot_name,
        memory_dir=memory_dir,
        use_memory=use_memory,
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        context_window=args.context_window,
        planner_timeout_s=args.planner_timeout_s,
        reasoning_effort=resolved_policy.reasoning_effort,
        codex_sandbox=resolved_policy.codex_sandbox,
        claude_code_max_budget_usd=args.claude_code_max_budget_usd,
        dashboard_events=dashboard_events,
        no_images=args.no_images,
        interactive=interactive,
        context_strategy=resolved_policy.context_strategy,
        strategy=resolved_policy.strategy,
    )


def stop_daemons(
    daemons: Sequence[ProcessDaemon],
    *,
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    """Stop owned daemons in reverse startup order, never skipping earlier ones."""
    first_error: Exception | None = None
    for daemon in reversed(daemons):
        try:
            daemon.stop()
        except Exception as exc:
            if on_error is not None:
                on_error(exc)
            elif first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def write_transcript(
    *,
    output_dir: Path,
    recipe_tag: str,
    task_desc: Mapping[str, Any],
    args: argparse.Namespace,
    resolved_policy: ResolvedPolicyConfig,
    elapsed_s: float,
    finish_result: dict[str, Any] | None,
    agent_error: str | None,
    environment_success: bool | None,
    stats: Mapping[str, Any],
    messages: Sequence[dict[str, Any]],
) -> Path:
    """Write ``transcript_<recipe_tag>.json`` atomically in ``output_dir``."""
    transcript_path = Path(output_dir) / f"transcript_{recipe_tag}.json"
    record = {
        **task_desc,
        "model": args.model,
        "policy_mode": args.policy_mode,
        "code_timeout_s": resolved_policy.code_timeout_s,
        "code_max_calls": resolved_policy.code_max_calls,
        "elapsed_s": round(elapsed_s, 1),
        "finish": finish_result,
        "error": agent_error,
        "environment_success": environment_success,
        "stats": dict(stats),
        "messages": serialize_messages(messages),
    }
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=transcript_path.parent,
        prefix=f".{transcript_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, default=str)
        os.replace(tmp_name, transcript_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return transcript_path


@dataclass
class TaskRunState:
    """Mutable execution state accumulated across sessions of one task run."""

    finish_result: dict[str, Any] | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    agent_error: str | None = None
    stop_info: dict[str, Any] | None = None
    stop_reason: str | None = None
    recipe_path: str = ""
    solved: bool = False
    environment_success: bool | None = None
    environment_metrics: dict[str, Any] = field(default_factory=dict)
    memory_manager: MemoryManager | None = None
    task_state: Any = None
    result: PlannerResult | None = None
    task_exception: BaseException | None = None
    cancelled_reason: str | None = None

    def record_failure(self, exc: Exception, *, cleanup: bool = False) -> None:
        """Record an execution or cleanup failure without losing prior evidence."""
        diagnostic = f"{type(exc).__name__}: {exc}"
        if not self.agent_error:
            self.agent_error = diagnostic
        elif diagnostic not in self.agent_error:
            self.agent_error += f"; {diagnostic}"
        self.task_exception = self.task_exception or exc
        boundary = (
            self.stop_info
            if self.stop_info is not None
            else self.stats.get("stop_info")
        )
        self.stop_info = {
            **(boundary if isinstance(boundary, Mapping) else {}),
            "category": "error",
        }
        if cleanup:
            self.stop_info["cleanup_complete"] = False

    def capture_result(self) -> PlannerResult | None:
        """Build the terminal ``PlannerResult`` payload for trajectory capture."""
        if self.result is None and self.agent_error is None:
            return None
        return PlannerResult(
            error=self.agent_error,
            stop_info=self.stop_info,
            stop_reason=self.stop_reason,
            stats=self.stats,
        )


@dataclass(frozen=True)
class FinalizedRun:
    """Normalized outcome produced after finalization and optional memory merge."""

    transcript_path: Path | None
    elapsed_s: float
    outcome: dict[str, Any]
    category: str
    agent_error: str | None
    task_error: str | None
    result_path: Path | None


@dataclass(frozen=True)
class SessionHooks:
    """Optional lifecycle callbacks supplied by CLI or Dashboard callers."""

    should_stop: Callable[[], bool] | None = None
    on_session_start: Callable[[Path], None] | None = None
    prepare_operator_input: Callable[[], Any] | None = None
    on_toolkit_ready: Callable[[Any], None] | None = None
    on_toolkit_cleanup: Callable[[Any], None] | None = None
    release_toolkit: Callable[[Any], None] | None = None


def _build_toolkit_for_session(
    *,
    robot_name: str,
    robot_spec: RobotSpec,
    args: argparse.Namespace,
    run_config: RunConfig,
    runtime_kwargs: Mapping[str, Any],
    dashboard_events: DashboardEventSink,
    state_output_dir: Path,
    operator_input: Any,
) -> Any:
    """Instantiate the robot toolkit for one planner session."""
    if robot_spec.supports_exploration:
        extra_kwargs: dict[str, Any] = {}
        if operator_input is not None:
            extra_kwargs["operator_input"] = operator_input
        arg_values = vars(args)
        return get_toolkit(
            robot_name,
            runtime_kwargs=runtime_kwargs,
            dashboard_events=dashboard_events,
            config=run_config,
            mode="exploration" if arg_values.get("explore", False) else "evaluation",
            attempts_per_session=arg_values.get("explore_attempts_per_session", 0),
            state_output_dir=state_output_dir,
            **extra_kwargs,
        )
    return get_toolkit(
        robot_name,
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        config=run_config,
    )


def execute_task_sessions(
    *,
    run_state: TaskRunState,
    args: argparse.Namespace,
    robot_spec: RobotSpec,
    run_config: RunConfig,
    resolved_policy: ResolvedPolicyConfig,
    output_dir: Path,
    prompt_vars: dict[str, Any],
    initial_user_message: str | None,
    runtime_kwargs: Mapping[str, Any],
    dashboard_events: DashboardEventSink,
    initial_planner: Any = None,
    interactive: bool = False,
    input_queue: queue.Queue[str | None] | None = None,
    dashboard_interaction: DashboardInteractionPort | None = None,
    hooks: SessionHooks | None = None,
) -> TaskRunState:
    """Run one or more exploration/evaluation planner sessions for a task.

    Phase invariant: each iteration owns one ``Toolkit`` instance, runs
    ``planner_policy`` and ``planner.solve``, drains active tools via
    ``hooks.release_toolkit`` (or ``toolkit.cancel_active_and_wait``) before
    collecting evaluation metrics, and always closes the toolkit before exiting
    the iteration.
    """
    from rpent.session.planner_capture import (
        end_planner_task,
        start_planner_task,
        task_config_snapshot,
    )

    session_hooks = hooks or SessionHooks()
    arg_values = vars(args)
    explore = bool(arg_values.get("explore", False))
    sessions = max(1, int(arg_values.get("explore_sessions", 1) or 1)) if explore else 1

    def _stopped() -> bool:
        return (
            session_hooks.should_stop()
            if session_hooks.should_stop is not None
            else False
        )

    if initial_user_message is not None and not _stopped():
        dashboard_events.emit(RunStartedEvent())

    session_message = initial_user_message
    planner = initial_planner
    robot_name = args.robot_name
    recipe_tag = run_config.recipe_tag

    for session_number in range(1, sessions + 1):
        if session_message is None or _stopped():
            break

        # Phase 1: Close any previous session's trajectory capture and clear
        # per-session terminal state while preserving aggregate usage stats.
        end_planner_task(
            run_state.task_state,
            run_state.result,
            finish_result=run_state.finish_result,
            environment_success=run_state.environment_success,
            exception=None,
        )
        run_state.task_state = None
        run_state.result = None
        run_state.agent_error = None
        run_state.environment_success = None
        run_state.environment_metrics = {}
        run_state.stop_info = None
        run_state.stop_reason = None
        run_state.stats = {
            key: value
            for key, value in run_state.stats.items()
            if key not in ("stop_info", "stop_reason")
        }

        if session_number > 1:
            logger.info(
                "=== handing off to agent %d/%d ===",
                session_number,
                sessions,
            )
            session_message = handoff_message(
                output_dir,
                session_number,
                sessions,
                is_real_robot=robot_spec.is_real_robot,
            )
            original_instruction = (
                initial_user_message
                if explore and robot_spec.supports_human_interactive_exploration
                else prompt_vars.get("initial_user_message")
            )
            if original_instruction:
                session_message += "\n\nOriginal operator task instruction:\n" + str(
                    original_instruction
                )
            planner = None

        state_output_dir = (
            output_dir / "sessions" / f"session_{session_number:03d}"
            if explore
            else output_dir
        )
        if explore and session_hooks.on_session_start is not None:
            session_hooks.on_session_start(state_output_dir)

        operator_input = (
            session_hooks.prepare_operator_input()
            if session_hooks.prepare_operator_input is not None
            else None
        )
        toolkit = _build_toolkit_for_session(
            robot_name=robot_name,
            robot_spec=robot_spec,
            args=args,
            run_config=run_config,
            runtime_kwargs=runtime_kwargs,
            dashboard_events=dashboard_events,
            state_output_dir=state_output_dir,
            operator_input=operator_input,
        )
        run_state.solved = False
        run_state.memory_manager = toolkit.memory
        run_state.finish_result = None
        if session_hooks.on_toolkit_ready is not None:
            session_hooks.on_toolkit_ready(toolkit)

        # Phase 2: Run the planner inside the active policy sandbox and
        # capture operator verdicts, solved status, and replay recipes.
        try:
            if planner is None:
                planner = build_planner_for_run(
                    args,
                    output_dir=output_dir,
                    recipe_tag=recipe_tag,
                    robot_name=robot_name,
                    memory_dir=prompt_vars.get("memory_dir"),
                    use_memory=run_config.use_memory,
                    resolved_policy=resolved_policy,
                    dashboard_events=dashboard_events,
                    interactive=interactive,
                )

            session_prompt_vars = {
                **prompt_vars,
                "session_number": session_number,
                "session_max": sessions,
            }
            with planner_policy(
                toolkit,
                args,
                Path(state_output_dir),
                session_prompt_vars,
                policy=resolved_policy,
            ) as (planner_tools, policy_prompt_vars):
                system_prompt = robot_spec.prompts.render(
                    "system",
                    variables=policy_prompt_vars,
                )
                if args.record_trajectory and args.planner != "flash":
                    recorded_system_prompt = planner.effective_system_prompt(
                        system_prompt
                    )
                    run_state.task_state = start_planner_task(
                        toolkit.state,
                        instruction=session_message,
                        system_prompt=recorded_system_prompt,
                        config=task_config_snapshot(
                            {
                                **vars(args),
                                **resolved_policy.snapshot_overrides(),
                            },
                            run_config,
                        ),
                        tools=planner_tools.list_tools(),
                    )

                solve_kwargs: dict[str, Any] = {
                    "system_prompt": system_prompt,
                    "user_message": session_message,
                    "toolkit": planner_tools,
                    "max_turns": resolved_policy.max_turns,
                }
                if dashboard_interaction is not None:
                    solve_kwargs["dashboard_interaction"] = dashboard_interaction
                else:
                    solve_kwargs["input_queue"] = input_queue
                result = planner.solve(**solve_kwargs)

            run_state.result = result
            run_state.finish_result = result.finish_result
            run_state.messages += result.messages
            run_state.stats = result.stats
            run_state.stop_info = result.stop_info
            run_state.stop_reason = result.stop_reason
            run_state.agent_error = result.error

            if toolkit.direct_verdict_requested:
                run_state.finish_result = toolkit.finalize_direct_verdict()
                if run_state.agent_error:
                    logger.info(
                        "Planner stopped after operator verdict: %s",
                        run_state.agent_error,
                    )
                    run_state.stats["planner_error_at_operator_verdict"] = (
                        run_state.agent_error
                    )

            if robot_spec.supports_exploration:
                run_state.solved = bool(toolkit.solved())
                run_state.environment_success = run_state.solved
                if args.policy_mode == "tools" and run_state.solved:
                    run_state.recipe_path = (
                        toolkit.write_recipe(recipe_tag) or run_state.recipe_path
                    )
        finally:
            # Phase 3: Record any active exception, drain tool workers before
            # querying final environment metrics, and always close the toolkit.
            active_exception = sys.exc_info()[1]
            if isinstance(active_exception, Exception):
                run_state.record_failure(active_exception)
            if session_hooks.on_toolkit_cleanup is not None:
                session_hooks.on_toolkit_cleanup(toolkit)
            drained = True
            if session_hooks.release_toolkit is not None:
                try:
                    session_hooks.release_toolkit(toolkit)
                except Exception as exc:
                    run_state.record_failure(exc, cleanup=True)
                    drained = False
            elif robot_spec.finalize_run is not None:
                try:
                    toolkit.cancel_active_and_wait()
                except Exception as exc:
                    run_state.record_failure(exc, cleanup=True)
                    drained = False
            if drained and robot_spec.finalize_run is not None:
                try:
                    run_state.environment_success = bool(toolkit.solved())
                    run_state.solved = run_state.environment_success
                    run_state.environment_metrics = toolkit.evaluation_metrics(
                        success=run_state.environment_success
                    )
                except Exception as exc:
                    run_state.record_failure(exc)
            try:
                toolkit.close()
            except Exception as exc:
                run_state.record_failure(exc, cleanup=True)

        if run_state.task_exception is not None:
            break
        if (
            run_state.solved
            or _stopped()
            or (run_state.finish_result or {}).get("operator_aborted")
            or (run_state.finish_result or {}).get("operator_finished")
        ):
            break
        handoff = exploration_handoff(run_state.result)
        if handoff == "stop":
            break
        if handoff == "recover" and session_number < sessions:
            logger.warning(
                "session %d/%d ended with %s; continuing with a fresh handoff",
                session_number,
                sessions,
                run_state.agent_error
                or (run_state.stop_info or {}).get("reason")
                or run_state.stop_reason
                or "unknown",
            )

    return run_state


def finalize_task_run(
    *,
    run_state: TaskRunState,
    args: argparse.Namespace,
    robot_spec: RobotSpec,
    run_config: RunConfig,
    resolved_policy: ResolvedPolicyConfig,
    output_dir: Path,
    started_at: float,
    skip_memory_merge: bool = False,
    soft_transcript_error: bool = False,
    on_memory_warning: Callable[[str], None] | None = None,
) -> FinalizedRun:
    """Finalize trajectory capture, transcript, robot result, and memory merge.

    Both CLI and Dashboard execute these stages in the same deterministic order:
    1. Close trajectory capture (``end_planner_task``).
    2. Write ``transcript_<recipe_tag>.json`` atomically (with ``"error"``).
    3. Invoke ``robot_spec.finalize_run`` so ``result.json`` is persisted before
       any memory merge runs.
    4. Resolve canonical stop outcome and merge exploration memory when clean.
    """
    from rpent.session.planner_capture import end_planner_task

    end_planner_task(
        run_state.task_state,
        run_state.capture_result(),
        finish_result=run_state.finish_result,
        environment_success=run_state.environment_success,
        exception=run_state.task_exception,
        cancelled_reason=run_state.cancelled_reason,
    )
    elapsed_s = time.time() - started_at

    transcript_path: Path | None = None
    try:
        transcript_path = write_transcript(
            output_dir=output_dir,
            recipe_tag=run_config.recipe_tag,
            task_desc=run_config.task_desc,
            args=args,
            resolved_policy=resolved_policy,
            elapsed_s=elapsed_s,
            finish_result=run_state.finish_result,
            agent_error=run_state.agent_error,
            environment_success=run_state.environment_success,
            stats=run_state.stats,
            messages=run_state.messages,
        )
    except Exception as exc:
        if not soft_transcript_error:
            raise
        logger.warning(
            "failed to write TaskRun transcript %s: %s",
            output_dir / f"transcript_{run_config.recipe_tag}.json",
            exc,
        )

    pre_finalize_outcome = resolve_stop_info(
        run_state.stop_info,
        reason=run_state.stop_reason,
        stats=run_state.stats,
        error=run_state.agent_error,
        finish_result=run_state.finish_result,
        cancelled_reason=run_state.cancelled_reason,
    )
    task_error = run_state.agent_error
    if pre_finalize_outcome["category"] == "error" and not task_error:
        task_error = f"Planner stopped: {pre_finalize_outcome['reason']}"
    elif pre_finalize_outcome["category"] == "cancelled" or (
        pre_finalize_outcome["category"] == "finish"
        and (run_state.finish_result or {}).get("operator_finished")
    ):
        task_error = None

    agent_error = run_state.agent_error
    result_path: Path | None = None
    if robot_spec.finalize_run is not None:
        try:
            result_path = robot_spec.finalize_run(
                RunFinalizationContext(
                    output_dir=Path(output_dir),
                    robot_name=robot_spec.name,
                    task_desc=dict(run_config.task_desc),
                    environment_success=run_state.environment_success,
                    environment_metrics=run_state.environment_metrics,
                    agent_error=agent_error,
                    elapsed_s=elapsed_s,
                    planner=args.planner,
                    model=args.model,
                    reasoning_effort=resolved_policy.reasoning_effort,
                    max_turns=resolved_policy.max_turns,
                    planner_timeout_s=args.planner_timeout_s,
                    finish_result=(
                        dict(run_state.finish_result)
                        if run_state.finish_result is not None
                        else None
                    ),
                    stats=dict(run_state.stats),
                    stop_info=run_state.stop_info,
                    stop_reason=run_state.stop_reason,
                    cancelled_reason=run_state.cancelled_reason,
                )
            )
            if result_path:
                logger.info("run result: %s", result_path)
        except Exception as exc:
            finalization_error = (
                f"result finalization failed: {type(exc).__name__}: {exc}"
            )
            previous_error = task_error or agent_error
            task_error = (
                f"{previous_error}; {finalization_error}"
                if previous_error
                else finalization_error
            )
            agent_error = (
                f"{agent_error}; {finalization_error}"
                if agent_error
                else finalization_error
            )
            logger.error("%s", agent_error)

    outcome = resolve_stop_info(
        run_state.stop_info,
        reason=run_state.stop_reason,
        stats=run_state.stats,
        error=agent_error,
        finish_result=run_state.finish_result,
        cancelled_reason=run_state.cancelled_reason,
    )
    category = outcome["category"]
    if category in ("error", "cancelled") and not agent_error:
        logger.info("Planner stopped: %s", outcome["reason"])

    arg_values = vars(args)
    if (
        arg_values.get("explore", False)
        and arg_values.get("auto_merge_memory", False)
        and not agent_error
        and category not in ("error", "cancelled")
        and not skip_memory_merge
        and run_state.memory_manager is not None
    ):
        try:
            merge_result = run_state.memory_manager.merge_memory(
                cell_tag=run_config.recipe_tag,
                run_state_dir=run_config.output_dir,
                solved=run_state.solved,
            )
            if merge_result:
                logger.info("memory merged: %s", merge_result)
        except Exception as exc:
            warning = f"memory finalization failed: {type(exc).__name__}: {exc}"
            if on_memory_warning is not None:
                logger.warning("%s", warning)
                on_memory_warning(warning)
            else:
                agent_error = warning
                task_error = warning
                logger.error("%s", agent_error)

    return FinalizedRun(
        transcript_path=transcript_path,
        elapsed_s=elapsed_s,
        outcome=outcome,
        category=category,
        agent_error=agent_error,
        task_error=task_error,
        result_path=result_path,
    )
