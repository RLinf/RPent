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

"""Shared helpers for CLI and Dashboard task runners."""

from __future__ import annotations

import argparse
import json
import queue
import signal
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from logging import Logger
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from rpent.evaluation import RunFinalizationContext
from rpent.planner.base import PlannerResult
from rpent.planner.stop import resolve_stop_info
from rpent.robots import RunConfig, get_robot_spec
from rpent.utils.mcp_servers import McpServerSpec, merge_mcp_servers
from rpent.utils.teardown import CleanupError, merge_interrupt

if TYPE_CHECKING:
    from rpent.cli.policy import ResolvedPolicyConfig
    from rpent.dashboard.events import DashboardEventSink
    from rpent.dashboard.state import DashboardState
    from rpent.memory.manager import MemoryManager
    from rpent.planner.base import Planner
    from rpent.robots.robot_spec import RobotSpec
    from rpent.robots.runtime import RobotRuntime
    from rpent.robots.session import RobotSession
    from rpent.session.base import EnvState
    from rpent.tools.human_in_the_loop import HumanInTheLoopInput
    from rpent.tools.toolkit import Toolkit

ExcInfo = tuple[type[BaseException] | None, BaseException | None, TracebackType | None]


@dataclass(frozen=True)
class ExplorationOptions:
    """Normalized exploration flags extracted at the CLI/Dashboard boundary."""

    explore: bool
    sessions: int
    attempts_per_session: int
    auto_merge_memory: bool

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> ExplorationOptions:
        """Build options from parsed CLI/dashboard ``args``.

        ``explore_sessions``, ``explore_attempts_per_session``, and
        ``auto_merge_memory`` are registered only by robot-specific
        ``add_cli_args`` hooks, so they are read via ``getattr`` here.
        ``attempts_per_session`` retains the raw integer even when
        ``explore`` is ``False`` so CLI validation still rejects negative
        values outside explore mode.
        """
        explore = bool(args.explore)
        raw_sessions = int(getattr(args, "explore_sessions", 1) or 1)
        attempts_per_session = int(
            getattr(args, "explore_attempts_per_session", 0) or 0
        )
        auto_merge_memory = bool(getattr(args, "auto_merge_memory", False))
        return cls(
            explore=explore,
            sessions=max(1, raw_sessions) if explore else 1,
            attempts_per_session=attempts_per_session,
            auto_merge_memory=auto_merge_memory,
        )


def _strip_images(value: Any) -> Any:
    """Return a copy of ``value`` with inline image payloads omitted.

    SDK objects are left untouched; ``json.dump(..., default=str)`` handles
    them at write time. Only the bulky base64 image blocks are replaced.
    """
    if isinstance(value, list):
        return [_strip_images(v) for v in value]
    if isinstance(value, dict):
        if value.get("type") == "image":
            return {"type": "image", "source": {"_omitted_for_transcript": True}}
        if value.get("type") == "image_url":
            return {"type": "image_url", "image_url": {"_omitted_for_transcript": True}}
        return {k: _strip_images(v) for k, v in value.items()}
    return value


def serialize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip inline image payloads from messages before writing the transcript."""
    return [
        {
            **{k: v for k, v in m.items() if k != "content"},
            "content": _strip_images(m.get("content")),
        }
        for m in messages
    ]


def handoff_message(
    output_dir: str | Path,
    session_number: int,
    session_max: int,
    *,
    robot_name: str,
    get_robot_spec_fn: Callable[[str], RobotSpec] | None = None,
) -> str:
    """Build the opening message for a continuation session."""
    attempts_dir = Path(output_dir) / "attempts"
    prior = (
        sorted(p.name for p in attempts_dir.glob("attempt_*_failed.json"))
        if attempts_dir.is_dir()
        else []
    )
    spec = (get_robot_spec_fn or get_robot_spec)(robot_name)
    if spec.is_real_robot:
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
        reset_note = "A fresh toolkit has already restored a clean scene; inspect it before acting."
    return (
        f"You are agent {session_number} of up to {session_max} on this cell. "
        f"{len(prior)} attempt(s) by earlier agents are archived in "
        f"{attempts_dir}/ ({', '.join(prior) if prior else 'none yet'}), and their "
        "working notes are in the memory inbox under wip/.\n\n"
        "Read every archive and the working notes before acting. Do not repeat "
        f"failed approaches. {reset_note}"
    )


def with_shared_mcp_servers(
    run_config: RunConfig,
    shared_servers: tuple[McpServerSpec, ...],
) -> RunConfig:
    """Merge shared MCP servers into a robot's run config.

    Duplicate names are rejected so a robot cannot silently shadow a server
    from the shared config.
    """
    if not shared_servers:
        return run_config
    return replace(
        run_config,
        mcp_servers=merge_mcp_servers(run_config.mcp_servers, shared_servers),
    )


@dataclass
class TaskRunOutcome:
    """Mutable result accumulator for one TaskRun across continuation sessions."""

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
    task_state: EnvState | None = None
    result: PlannerResult | None = None
    task_exception: BaseException | None = None
    cancelled_reason: str | None = None
    received_signal: int | None = None
    cleanup_errors: list[CleanupError] = field(default_factory=list)

    def record_signal(self, signum: int) -> None:
        """Record a terminating signal without overwriting an earlier reason."""
        name = signal.Signals(signum).name
        if self.received_signal is None:
            self.received_signal = signum
        if self.cancelled_reason is None:
            self.cancelled_reason = name
        if self.stop_reason is None:
            self.stop_reason = name

    def record_failure(self, exc: Exception, *, cleanup: bool = False) -> None:
        """Append ``exc`` to diagnostics and mark the stop boundary as error."""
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

    def record_cleanup_error(self, cleanup_err: CleanupError) -> None:
        """Record a :class:`CleanupError` without losing primary failure data."""
        self.cleanup_errors.append(cleanup_err)
        err = cleanup_err.error
        if isinstance(err, Exception):
            self.record_failure(err, cleanup=True)
        else:
            self.record_failure(RuntimeError(str(cleanup_err)), cleanup=True)

    def record_runtime_errors(self, runtime: RobotRuntime) -> None:
        """Record any teardown failures captured when closing ``runtime``."""
        for cleanup_err in runtime.cleanup_errors:
            self.record_cleanup_error(cleanup_err)

    def reset_for_session(self) -> None:
        """Close the previous session's trajectory capture and reset per-session fields."""
        from rpent.session.planner_capture import end_planner_task

        end_planner_task(
            self.task_state,
            self.result,
            finish_result=self.finish_result,
            environment_success=self.environment_success,
            exception=None,
        )
        self.task_state = None
        self.result = None
        self.finish_result = None
        self.agent_error = None
        self.environment_success = None
        self.environment_metrics = {}
        self.stop_info = None
        self.stop_reason = None
        self.solved = False
        self.stats = {
            key: value
            for key, value in self.stats.items()
            if key not in ("stop_info", "stop_reason")
        }

    def end_capture(self) -> None:
        """Finalize planner trajectory capture for the terminal run boundary."""
        from rpent.session.planner_capture import end_planner_task

        capture_result = (
            PlannerResult(
                error=self.agent_error,
                stop_info=self.stop_info,
                stop_reason=self.stop_reason,
                stats=self.stats,
            )
            if self.result is not None or self.agent_error is not None
            else None
        )
        end_planner_task(
            self.task_state,
            capture_result,
            finish_result=self.finish_result,
            environment_success=self.environment_success,
            exception=self.task_exception,
            cancelled_reason=self.cancelled_reason,
        )


def build_robot_session(
    *,
    open_robot_session_fn: Callable[..., RobotSession],
    robot_name: str,
    robot_spec: RobotSpec,
    runtime_kwargs: Mapping[str, Any],
    dashboard_events: DashboardEventSink,
    run_config: RunConfig,
    state_output_dir: Path,
    explore: bool,
    attempts_per_session: int,
    operator: HumanInTheLoopInput | None,
) -> RobotSession:
    """Open the per-session :class:`RobotSession` for either CLI or Dashboard runs."""
    kwargs: dict[str, Any] = {
        "runtime_kwargs": runtime_kwargs,
        "dashboard_events": dashboard_events,
        "config": run_config,
    }
    if robot_spec.supports_exploration:
        kwargs["mode"] = "exploration" if explore else "evaluation"
        kwargs["attempts_per_session"] = attempts_per_session
        kwargs["state_output_dir"] = state_output_dir
        if operator is not None:
            kwargs["operator_input"] = operator
    return open_robot_session_fn(robot_name, **kwargs)


def exit_cm_safely(
    cm: AbstractContextManager[object],
    exc_info: ExcInfo,
    outcome: TaskRunOutcome,
    interrupt: BaseException | None,
) -> tuple[BaseException | None, bool]:
    """Exit ``cm`` without letting cleanup exceptions mask interrupts or failures.

    Returns ``(interrupt, exited_cleanly)``.
    """
    try:
        cm.__exit__(*exc_info)
    except KeyboardInterrupt as exc:
        return merge_interrupt(interrupt, exc), False
    except Exception as exc:
        # Cleanup exceptions are recorded via record_failure(..., cleanup=True)
        # so they never mask an active interrupt or task failure.
        outcome.record_failure(exc, cleanup=True)
        return interrupt, False
    except BaseException as exc:
        return merge_interrupt(interrupt, exc), False
    return interrupt, True


def start_trajectory_capture(
    *,
    args: argparse.Namespace,
    run_config: RunConfig,
    resolved_policy: ResolvedPolicyConfig,
    toolkit: Toolkit,
    planner: Planner,
    planner_tools: Toolkit,
    system_prompt: str,
    session_message: str,
) -> EnvState:
    """Start planner trajectory recording for the active session."""
    from rpent.session.planner_capture import start_planner_task, task_config_snapshot

    recorded_system_prompt = planner.effective_system_prompt(system_prompt)
    return start_planner_task(
        toolkit.state,
        instruction=session_message,
        system_prompt=recorded_system_prompt,
        config=task_config_snapshot(
            {**vars(args), **resolved_policy.snapshot_overrides()},
            run_config,
        ),
        tools=planner_tools.list_tools(),
    )


def apply_planner_result(outcome: TaskRunOutcome, result: PlannerResult) -> None:
    """Copy a session's :class:`PlannerResult` into ``outcome``."""
    outcome.result = result
    outcome.finish_result = result.finish_result
    outcome.messages += result.messages
    outcome.stats = result.stats
    outcome.stop_info = result.stop_info
    outcome.stop_reason = result.stop_reason
    outcome.agent_error = result.error


def collect_toolkit_outcome(
    toolkit: Toolkit,
    outcome: TaskRunOutcome,
    *,
    robot_spec: RobotSpec,
    policy_mode: str,
    recipe_tag: str,
    on_direct_verdict_error: Callable[[str], None] | None = None,
) -> None:
    """Read verdict, solved status, recipe, and metrics from a quiescent toolkit.

    Call only after session bindings have exited cleanly so no tool or operator
    callback is active against ``toolkit``. Independent post-session steps are
    isolated so one failure is recorded without skipping the others.
    """
    if (
        robot_spec.supports_human_interactive_exploration
        and toolkit.direct_verdict_requested
        and outcome.task_exception is None
    ):
        try:
            outcome.finish_result = toolkit.finalize_direct_verdict()
            if outcome.agent_error:
                if on_direct_verdict_error is not None:
                    on_direct_verdict_error(outcome.agent_error)
                outcome.stats["planner_error_at_operator_verdict"] = outcome.agent_error
        except Exception as exc:
            outcome.record_failure(exc, cleanup=False)

    cached_solved: bool | None = None
    if robot_spec.supports_exploration or robot_spec.finalize_run is not None:
        try:
            cached_solved = bool(toolkit.solved())
            outcome.solved = cached_solved
            outcome.environment_success = cached_solved
        except Exception as exc:
            outcome.record_failure(exc, cleanup=False)

    if (
        robot_spec.supports_exploration
        and policy_mode == "tools"
        and cached_solved
        and outcome.task_exception is None
    ):
        try:
            outcome.recipe_path = (
                toolkit.write_recipe(recipe_tag) or outcome.recipe_path
            )
        except Exception as exc:
            outcome.record_failure(exc, cleanup=False)

    if robot_spec.finalize_run is not None and cached_solved is not None:
        try:
            outcome.environment_metrics = toolkit.evaluation_metrics(
                success=cached_solved
            )
        except Exception as exc:
            outcome.record_failure(exc, cleanup=False)


def run_bound_session(
    *,
    args: argparse.Namespace,
    robot_spec: RobotSpec,
    run_config: RunConfig,
    resolved_policy: ResolvedPolicyConfig,
    session: RobotSession,
    planner: Planner,
    session_message: str,
    outcome: TaskRunOutcome,
    bind_cm: AbstractContextManager[object],
    policy_cm_factory: Callable[
        [], AbstractContextManager[tuple[Toolkit, dict[str, Any]]]
    ],
    input_queue: queue.Queue[str | None] | None = None,
    dashboard_interaction: DashboardState | None = None,
    on_direct_verdict_error: Callable[[str], None] | None = None,
) -> KeyboardInterrupt | None:
    """Run one planner session with strict LIFO binding, policy, and session teardown."""
    toolkit = session.toolkit
    interrupt: KeyboardInterrupt | None = None
    unwinding_base_exc: BaseException | None = None
    pending_base_exc: BaseException | None = None
    bind_clean = False
    active_bind: AbstractContextManager[object] | None = bind_cm
    bind_exc: ExcInfo = (None, None, None)
    policy_cm: AbstractContextManager[tuple[Toolkit, dict[str, Any]]] | None = None
    policy_exc: ExcInfo = (None, None, None)
    try:
        try:
            bind_cm.__enter__()
        except KeyboardInterrupt as exc:
            interrupt = exc
            active_bind = None
        except Exception as exc:
            outcome.record_failure(exc, cleanup=False)
            active_bind = None
        except BaseException as exc:
            unwinding_base_exc = exc
            active_bind = None
            raise

        if active_bind is not None:
            policy_entered = False
            try:
                policy_cm = policy_cm_factory()
                planner_tools, policy_prompt_vars = policy_cm.__enter__()
                policy_entered = True
                system_prompt = robot_spec.prompts.render(
                    "system", variables=policy_prompt_vars
                )
                if args.record_trajectory and args.planner != "flash":
                    outcome.task_state = start_trajectory_capture(
                        args=args,
                        run_config=run_config,
                        resolved_policy=resolved_policy,
                        toolkit=toolkit,
                        planner=planner,
                        planner_tools=planner_tools,
                        system_prompt=system_prompt,
                        session_message=session_message,
                    )
                solve_kwargs: dict[str, Any] = {}
                if input_queue is not None:
                    solve_kwargs["input_queue"] = input_queue
                if dashboard_interaction is not None:
                    solve_kwargs["dashboard_interaction"] = dashboard_interaction
                result = planner.solve(
                    system_prompt=system_prompt,
                    user_message=session_message,
                    toolkit=planner_tools,
                    max_turns=resolved_policy.max_turns,
                    **solve_kwargs,
                )
                apply_planner_result(outcome, result)
            except KeyboardInterrupt as exc:
                interrupt = exc
                bind_exc = policy_exc = (type(exc), exc, exc.__traceback__)
            except Exception as exc:
                outcome.record_failure(exc, cleanup=False)
                bind_exc = policy_exc = (type(exc), exc, exc.__traceback__)
            except BaseException as exc:
                unwinding_base_exc = exc
                bind_exc = policy_exc = (type(exc), exc, exc.__traceback__)
                raise
            finally:

                def _absorb_exit(
                    cm: AbstractContextManager[object],
                    exc_info: ExcInfo,
                ) -> bool:
                    nonlocal interrupt, pending_base_exc
                    merged, clean = exit_cm_safely(
                        cm,
                        exc_info,
                        outcome,
                        merge_interrupt(
                            interrupt,
                            merge_interrupt(unwinding_base_exc, pending_base_exc),
                        ),
                    )
                    if isinstance(merged, KeyboardInterrupt):
                        interrupt = merged
                    elif merged is not None and merged is not unwinding_base_exc:
                        pending_base_exc = merge_interrupt(pending_base_exc, merged)
                    return clean

                try:
                    if policy_entered and policy_cm is not None:
                        _absorb_exit(policy_cm, policy_exc)
                finally:
                    bind_clean = _absorb_exit(active_bind, bind_exc)

        if bind_clean and interrupt is None and pending_base_exc is None:
            try:
                collect_toolkit_outcome(
                    toolkit,
                    outcome,
                    robot_spec=robot_spec,
                    policy_mode=args.policy_mode,
                    recipe_tag=run_config.recipe_tag,
                    on_direct_verdict_error=on_direct_verdict_error,
                )
            except KeyboardInterrupt as exc:
                interrupt = exc
            except BaseException as exc:
                unwinding_base_exc = exc
                raise
    finally:
        close_exc: BaseException | None = None
        try:
            session.close()
        except BaseException as exc:
            close_exc = exc
        for cleanup_err in session.errors:
            outcome.record_cleanup_error(cleanup_err)
        base_close_exc: BaseException | None = None
        if close_exc is not None:
            if isinstance(close_exc, Exception):
                if all(ce.error is not close_exc for ce in session.errors):
                    outcome.record_failure(close_exc, cleanup=True)
            else:
                base_close_exc = close_exc

        active_base = merge_interrupt(unwinding_base_exc, pending_base_exc)
        active = merge_interrupt(interrupt, active_base)
        preferred = merge_interrupt(active, base_close_exc)

        if isinstance(preferred, KeyboardInterrupt):
            if unwinding_base_exc is not None:
                raise preferred
            interrupt = preferred
        elif preferred is not None:
            if unwinding_base_exc is not None:
                if preferred is not unwinding_base_exc:
                    raise preferred
            else:
                raise preferred
    return interrupt


def write_transcript(
    *,
    output_dir: Path,
    run_config: RunConfig,
    args: argparse.Namespace,
    resolved_policy: ResolvedPolicyConfig,
    elapsed_s: float,
    outcome: TaskRunOutcome,
    logger: Logger,
    include_error: bool = False,
) -> Path:
    """Append the run transcript JSON record and return its path."""
    transcript_path = output_dir / f"transcript_{run_config.recipe_tag}.json"
    record: dict[str, Any] = {
        **run_config.task_desc,
        "model": args.model,
        "policy_mode": args.policy_mode,
        "code_timeout_s": resolved_policy.code_timeout_s,
        "code_max_calls": resolved_policy.code_max_calls,
        "elapsed_s": round(elapsed_s, 1),
        "finish": outcome.finish_result,
    }
    if include_error:
        record["error"] = outcome.agent_error
    record["environment_success"] = outcome.environment_success
    record["stats"] = outcome.stats
    record["messages"] = serialize_messages(outcome.messages)
    try:
        with open(transcript_path, "a") as transcript_file:
            json.dump(record, transcript_file, indent=2, default=str)
    except Exception as exc:
        logger.warning("Failed to write transcript %s: %s", transcript_path, exc)
    return transcript_path


def finalize_run_result(
    *,
    robot_spec: RobotSpec,
    output_dir: Path,
    run_config: RunConfig,
    args: argparse.Namespace,
    resolved_policy: ResolvedPolicyConfig,
    elapsed_s: float,
    outcome: TaskRunOutcome,
    logger: Logger,
) -> tuple[str | None, bool]:
    """Call ``robot_spec.finalize_run`` if configured.

    Returns ``(result_path, failed)``; on error, appends the diagnostic to
    ``outcome.agent_error``.
    """
    if robot_spec.finalize_run is None:
        return None, False
    try:
        result_path = robot_spec.finalize_run(
            RunFinalizationContext(
                output_dir=Path(output_dir),
                robot_name=robot_spec.name,
                task_desc=dict(run_config.task_desc),
                environment_success=outcome.environment_success,
                environment_metrics=outcome.environment_metrics,
                agent_error=outcome.agent_error,
                elapsed_s=elapsed_s,
                planner=args.planner,
                model=args.model,
                reasoning_effort=resolved_policy.reasoning_effort,
                max_turns=resolved_policy.max_turns,
                planner_timeout_s=args.planner_timeout_s,
                finish_result=(
                    dict(outcome.finish_result)
                    if outcome.finish_result is not None
                    else None
                ),
                stats=dict(outcome.stats),
                stop_info=outcome.stop_info,
                stop_reason=outcome.stop_reason,
                cancelled_reason=outcome.cancelled_reason,
            )
        )
        return (str(result_path) if result_path else None), False
    except Exception as exc:
        finalization_error = f"result finalization failed: {type(exc).__name__}: {exc}"
        outcome.agent_error = (
            f"{outcome.agent_error}; {finalization_error}"
            if outcome.agent_error
            else finalization_error
        )
        logger.warning("%s", finalization_error)
        return None, True


def merge_exploration_memory(
    *,
    explore: bool,
    auto_merge_memory: bool,
    run_config: RunConfig,
    outcome: TaskRunOutcome,
    stop_outcome: Mapping[str, Any],
    logger: Logger,
    cancelled: bool = False,
) -> str | None:
    """Merge exploration memory if eligible; return error text on failure."""
    category = stop_outcome["category"]
    if not (
        explore
        and auto_merge_memory
        and not outcome.agent_error
        and category not in ("error", "cancelled")
        and not cancelled
        and outcome.memory_manager is not None
    ):
        return None
    try:
        merge_result = outcome.memory_manager.merge_memory(
            cell_tag=run_config.recipe_tag,
            run_state_dir=run_config.output_dir,
            solved=outcome.solved,
        )
        if merge_result:
            logger.info("memory merged: %s", merge_result)
        return None
    except Exception as exc:
        warning = f"memory finalization failed: {type(exc).__name__}: {exc}"
        logger.error("%s", warning)
        return warning


def resolve_task_outcome(outcome: TaskRunOutcome) -> dict[str, Any]:
    """Compute the normalized stop classification for ``outcome``."""
    return resolve_stop_info(
        outcome.stop_info,
        reason=outcome.stop_reason,
        stats=outcome.stats,
        error=outcome.agent_error,
        finish_result=outcome.finish_result,
        cancelled_reason=outcome.cancelled_reason,
    )
