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
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from logging import Logger
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.cli.policy import planner_policy
from rpent.dashboard.events import RunStartedEvent
from rpent.evaluation import RunFinalizationContext
from rpent.planner.base import PlannerResult, exploration_handoff
from rpent.planner.stop import resolve_stop_info
from rpent.robots import RunConfig, get_robot_spec
from rpent.utils.mcp_servers import McpServerSpec, merge_mcp_servers

if TYPE_CHECKING:
    from rpent.cli.policy import ResolvedPolicyConfig
    from rpent.dashboard.events import DashboardEventSink
    from rpent.dashboard.state import DashboardState
    from rpent.memory.manager import MemoryManager
    from rpent.planner.base import Planner
    from rpent.robots.robot_spec import RobotSpec
    from rpent.robots.session import RobotSession
    from rpent.session.base import EnvState
    from rpent.tools.human_in_the_loop import HumanInTheLoopInput
    from rpent.tools.toolkit import Toolkit


def _strip_images(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_images(v) for v in value]
    if isinstance(value, dict):
        if value.get("type") in ("image", "image_url"):
            key = "source" if value["type"] == "image" else "image_url"
            return {"type": value["type"], key: {"_omitted_for_transcript": True}}
        return {k: _strip_images(v) for k, v in value.items()}
    return value


def serialize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip inline image payloads from messages before writing the transcript."""
    return [{**m, "content": _strip_images(m.get("content"))} for m in messages]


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
    run_config: RunConfig, shared_servers: tuple[McpServerSpec, ...]
) -> RunConfig:
    """Merge shared MCP servers into ``run_config``."""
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
    cleanup_errors: list[str] = field(default_factory=list)

    def record_failure(self, exc: Exception | str, *, cleanup: bool = False) -> None:
        """Append ``exc`` to diagnostics and mark the stop boundary as error."""
        msg = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
        if not self.agent_error:
            self.agent_error = msg
        elif msg not in self.agent_error:
            self.agent_error += f"; {msg}"
        if self.task_exception is None:
            self.task_exception = (
                exc if isinstance(exc, Exception) else RuntimeError(exc)
            )
        boundary = (
            self.stop_info
            if self.stop_info is not None
            else self.stats.get("stop_info")
        )
        self.stop_info = {
            **(boundary if isinstance(boundary, Mapping) else {}),
            "category": "error",
            **({"cleanup_complete": False} if cleanup else {}),
        }

    def record_cleanup_errors(self, errors: list[str]) -> None:
        """Record teardown error strings captured by ``RobotRuntime``."""
        for err in errors:
            self.cleanup_errors.append(err)
            self.record_failure(err, cleanup=True)

    def reset_for_session(self) -> None:
        """Close the prior session's capture and reset per-session fields."""
        from rpent.session.planner_capture import end_planner_task

        end_planner_task(
            self.task_state,
            self.result,
            finish_result=self.finish_result,
            environment_success=self.environment_success,
            exception=None,
        )
        self.task_state = self.result = self.finish_result = None
        self.agent_error = self.stop_info = self.stop_reason = None
        self.environment_success = None
        self.environment_metrics = {}
        self.solved = False
        self.stats = {
            k: v for k, v in self.stats.items() if k not in ("stop_info", "stop_reason")
        }

    def end_capture(self) -> None:
        """Finalize planner trajectory capture for the terminal run boundary."""
        from rpent.session.planner_capture import end_planner_task

        capture = (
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
            capture,
            finish_result=self.finish_result,
            environment_success=self.environment_success,
            exception=self.task_exception,
            cancelled_reason=self.cancelled_reason,
        )


@dataclass
class TaskRunContext:
    """Shared parameters for one CLI or Dashboard TaskRun."""

    args: argparse.Namespace
    robot_spec: RobotSpec
    run_config: RunConfig
    resolved_policy: ResolvedPolicyConfig
    output_dir: Path
    dashboard_events: DashboardEventSink
    logger: Logger
    outcome: TaskRunOutcome = field(default_factory=TaskRunOutcome)
    explore: bool = False
    explore_sessions: int = 1
    attempts_per_session: int = 0
    auto_merge_memory: bool = False

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.explore = bool(self.args.explore)
        raw_args = vars(self.args)
        raw_sessions = int(raw_args.get("explore_sessions") or 1)
        self.explore_sessions = max(1, raw_sessions) if self.explore else 1
        self.attempts_per_session = int(
            raw_args.get("explore_attempts_per_session") or 0
        )
        self.auto_merge_memory = bool(raw_args.get("auto_merge_memory", False))


def build_session_planner(
    build_planner_fn: Callable[..., Planner],
    ctx: TaskRunContext,
    *,
    memory_dir: Any,
    use_memory: bool,
    interactive: bool | None = None,
) -> Planner:
    """Build a planner instance from ``ctx``."""
    args, policy = ctx.args, ctx.resolved_policy
    kw: dict[str, Any] = {
        "output_dir": ctx.output_dir,
        "recipe_tag": ctx.run_config.recipe_tag,
        "robot_name": ctx.robot_spec.name,
        "base_url": args.base_url,
        "model": args.model,
        "memory_dir": memory_dir,
        "use_memory": use_memory,
        "max_tokens": args.max_tokens,
        "context_window": args.context_window,
        "planner_timeout_s": args.planner_timeout_s,
        "reasoning_effort": policy.reasoning_effort,
        "codex_sandbox": policy.codex_sandbox,
        "claude_code_max_budget_usd": args.claude_code_max_budget_usd,
        "dashboard_events": ctx.dashboard_events,
        "no_images": args.no_images,
        "context_strategy": policy.context_strategy,
        "strategy": policy.strategy,
    }
    if interactive is not None:
        kw["interactive"] = interactive
    return build_planner_fn(args.planner, **kw)


def collect_toolkit_outcome(
    toolkit: Toolkit,
    outcome: TaskRunOutcome,
    *,
    robot_spec: RobotSpec,
    policy_mode: str,
    recipe_tag: str,
    on_direct_verdict_error: Callable[[str], None] | None = None,
) -> None:
    """Read verdict, solved status, recipe, and metrics from a quiescent toolkit."""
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
            outcome.record_failure(exc)

    solved: bool | None = None
    if robot_spec.supports_exploration or robot_spec.finalize_run is not None:
        try:
            solved = bool(toolkit.solved())
            outcome.solved = outcome.environment_success = solved
        except Exception as exc:
            outcome.record_failure(exc)

    if (
        robot_spec.supports_exploration
        and policy_mode == "tools"
        and solved
        and outcome.task_exception is None
    ):
        try:
            outcome.recipe_path = (
                toolkit.write_recipe(recipe_tag) or outcome.recipe_path
            )
        except Exception as exc:
            outcome.record_failure(exc)

    if robot_spec.finalize_run is not None and solved is not None:
        try:
            outcome.environment_metrics = toolkit.evaluation_metrics(success=solved)
        except Exception as exc:
            outcome.record_failure(exc)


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
) -> None:
    """Run one planner session with native LIFO context-manager teardown."""
    toolkit = session.toolkit
    body_entered = False
    try:
        with bind_cm, policy_cm_factory() as (planner_tools, policy_vars):
            body_entered = True
            system_prompt = robot_spec.prompts.render("system", variables=policy_vars)
            if args.record_trajectory and args.planner != "flash":
                from rpent.session.planner_capture import (
                    start_planner_task,
                    task_config_snapshot,
                )

                outcome.task_state = start_planner_task(
                    toolkit.state,
                    instruction=session_message,
                    system_prompt=planner.effective_system_prompt(system_prompt),
                    config=task_config_snapshot(
                        {**vars(args), **resolved_policy.snapshot_overrides()},
                        run_config,
                    ),
                    tools=planner_tools.list_tools(),
                )
            solve_kw: dict[str, Any] = {}
            if input_queue is not None:
                solve_kw["input_queue"] = input_queue
            if dashboard_interaction is not None:
                solve_kw["dashboard_interaction"] = dashboard_interaction
            try:
                res = planner.solve(
                    system_prompt=system_prompt,
                    user_message=session_message,
                    toolkit=planner_tools,
                    max_turns=resolved_policy.max_turns,
                    **solve_kw,
                )
                outcome.result = res
                outcome.finish_result = res.finish_result
                outcome.messages += res.messages
                outcome.stats = res.stats
                outcome.stop_info = res.stop_info
                outcome.stop_reason = res.stop_reason
                outcome.agent_error = res.error
            except Exception as exc:
                outcome.record_failure(exc)
        collect_toolkit_outcome(
            toolkit,
            outcome,
            robot_spec=robot_spec,
            policy_mode=args.policy_mode,
            recipe_tag=run_config.recipe_tag,
            on_direct_verdict_error=on_direct_verdict_error,
        )
    except Exception as exc:
        outcome.record_failure(exc, cleanup=body_entered)
    finally:
        try:
            session.close()
        except Exception as close_exc:
            if all(err is not close_exc for _, err in session.errors):
                outcome.cleanup_errors.append(f"session.close: {close_exc}")
                outcome.record_failure(close_exc, cleanup=True)
        finally:
            for name, err in session.errors:
                outcome.cleanup_errors.append(f"{name}: {err}")
                outcome.record_failure(err, cleanup=True)


@contextmanager
def _guard_operator(op: HumanInTheLoopInput, log: Logger) -> Iterator[None]:
    """Close ``op`` on exit without masking an active primary exception."""
    try:
        yield
    except BaseException:
        try:
            op.close()
        except Exception:
            log.warning("operator close failed during cleanup", exc_info=True)
        raise
    op.close()


def run_task_sessions(
    ctx: TaskRunContext,
    *,
    runtime_kwargs: Mapping[str, Any],
    prompt_vars: Mapping[str, Any],
    initial_message: str,
    open_robot_session_fn: Callable[..., RobotSession],
    build_planner_fn: Callable[..., Planner],
    bind_cm_factory: Callable[
        [Toolkit, HumanInTheLoopInput | None, bool], AbstractContextManager[object]
    ],
    get_robot_spec_fn: Callable[[str], RobotSpec] | None = None,
    initial_planner: Planner | None = None,
    interactive: bool | None = None,
    operator: HumanInTheLoopInput | None = None,
    operator_factory: Callable[[], HumanInTheLoopInput] | None = None,
    input_queue: queue.Queue[str | None] | None = None,
    dashboard_interaction: DashboardState | None = None,
    on_session_start: Callable[[Path], None] | None = None,
    on_direct_verdict_error: Callable[[str], None] | None = None,
    on_interrupt: Callable[[], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    stop_on_operator_abort: bool = False,
) -> None:
    """Execute sequential planner sessions with shared LIFO teardown."""
    if should_stop is not None and should_stop():
        return
    outcome, spec, msg = ctx.outcome, ctx.robot_spec, initial_message
    try:
        ctx.dashboard_events.emit(RunStartedEvent())
        for num in range(1, ctx.explore_sessions + 1):
            if should_stop is not None and should_stop():
                break
            outcome.reset_for_session()
            if num > 1:
                ctx.logger.info(
                    "=== handing off to agent %d/%d ===", num, ctx.explore_sessions
                )
                msg = handoff_message(
                    ctx.output_dir,
                    num,
                    ctx.explore_sessions,
                    robot_name=spec.name,
                    get_robot_spec_fn=get_robot_spec_fn,
                )
                if prompt_vars.get("initial_user_message"):
                    msg += "\n\nOriginal operator task instruction:\n" + str(
                        prompt_vars["initial_user_message"]
                    )
            planner = (
                initial_planner
                if num == 1 and initial_planner is not None
                else build_session_planner(
                    build_planner_fn,
                    ctx,
                    memory_dir=prompt_vars.get("memory_dir"),
                    use_memory=ctx.run_config.use_memory
                    if initial_planner is None
                    else ctx.args.policy_mode == "tools",
                    interactive=interactive,
                )
            )
            sess_vars = (
                {
                    **prompt_vars,
                    "session_number": num,
                    "session_max": ctx.explore_sessions,
                }
                if (num > 1 or ctx.explore)
                else dict(prompt_vars)
            )
            state_dir = (
                ctx.output_dir / "sessions" / f"session_{num:03d}"
                if ctx.explore
                else ctx.output_dir
            )
            if ctx.explore and on_session_start is not None:
                on_session_start(state_dir)

            with ExitStack() as stack:
                op = operator
                if operator_factory is not None:
                    op = operator_factory()
                    stack.enter_context(_guard_operator(op, ctx.logger))
                sess_kw: dict[str, Any] = {
                    "runtime_kwargs": runtime_kwargs,
                    "dashboard_events": ctx.dashboard_events,
                    "config": ctx.run_config,
                }
                if spec.supports_exploration:
                    sess_kw["mode"] = "exploration" if ctx.explore else "evaluation"
                    sess_kw["attempts_per_session"] = ctx.attempts_per_session
                    sess_kw["state_output_dir"] = state_dir
                    if op is not None:
                        sess_kw["operator_input"] = op
                session = open_robot_session_fn(spec.name, **sess_kw)
                # Guards pre-handoff/interrupted teardown; no-op after run_bound_session closes it.
                stack.callback(session.close)
                tk = session.toolkit
                outcome.memory_manager = tk.memory
                run_bound_session(
                    args=ctx.args,
                    robot_spec=spec,
                    run_config=ctx.run_config,
                    resolved_policy=ctx.resolved_policy,
                    session=session,
                    planner=planner,
                    session_message=msg,
                    outcome=outcome,
                    bind_cm=bind_cm_factory(
                        tk, op, bool(ctx.explore and op is not None)
                    ),
                    policy_cm_factory=lambda: planner_policy(
                        tk,
                        ctx.args,
                        Path(state_dir),
                        sess_vars,
                        policy=ctx.resolved_policy,
                    ),
                    input_queue=input_queue,
                    dashboard_interaction=dashboard_interaction,
                    on_direct_verdict_error=on_direct_verdict_error,
                )

            if outcome.task_exception is not None or outcome.solved:
                break
            if should_stop is not None and should_stop():
                break
            if outcome.finish_result is not None and (
                outcome.finish_result.get("operator_finished")
                or (
                    stop_on_operator_abort
                    and outcome.finish_result.get("operator_aborted")
                )
            ):
                break
            handoff = exploration_handoff(outcome.result)
            if handoff == "stop":
                break
            if handoff == "recover" and num < ctx.explore_sessions:
                ctx.logger.warning(
                    "session %d/%d ended with %s; continuing with a fresh handoff",
                    num,
                    ctx.explore_sessions,
                    outcome.agent_error
                    or (outcome.stop_info or {}).get("reason")
                    or outcome.stop_reason
                    or "unknown",
                )
    except KeyboardInterrupt:
        outcome.cancelled_reason = "operator"
        if on_interrupt is not None:
            on_interrupt()
        ctx.logger.info("Interrupted by operator.")
    except Exception as exc:
        outcome.record_failure(exc)
        ctx.logger.error("EXCEPTION in agent loop: %s", outcome.agent_error)


def write_transcript(
    ctx: TaskRunContext, *, elapsed_s: float, include_error: bool = False
) -> Path:
    """Append the run transcript JSON record and return its path."""
    o, policy = ctx.outcome, ctx.resolved_policy
    path = ctx.output_dir / f"transcript_{ctx.run_config.recipe_tag}.json"
    record: dict[str, Any] = {
        **ctx.run_config.task_desc,
        "model": ctx.args.model,
        "policy_mode": ctx.args.policy_mode,
        "code_timeout_s": policy.code_timeout_s,
        "code_max_calls": policy.code_max_calls,
        "elapsed_s": round(elapsed_s, 1),
        "finish": o.finish_result,
        **({"error": o.agent_error} if include_error else {}),
        "environment_success": o.environment_success,
        "stats": o.stats,
        "messages": serialize_messages(o.messages),
    }
    try:
        with open(path, "a") as f:
            json.dump(record, f, indent=2, default=str)
    except Exception as exc:
        ctx.logger.warning("Failed to write transcript %s: %s", path, exc)
    return path


def finalize_task_run(
    ctx: TaskRunContext, *, elapsed_s: float, cancelled: bool = False
) -> tuple[dict[str, Any], str | None, str | None, bool]:
    """Close capture, classify stop info, merge memory, and finalize run result."""
    o, spec, cfg, args, policy = (
        ctx.outcome,
        ctx.robot_spec,
        ctx.run_config,
        ctx.args,
        ctx.resolved_policy,
    )
    o.end_capture()
    stop = resolve_stop_info(
        o.stop_info,
        reason=o.stop_reason,
        stats=o.stats,
        error=o.agent_error,
        finish_result=o.finish_result,
        cancelled_reason=o.cancelled_reason,
    )
    merge_err: str | None = None
    if (
        ctx.explore
        and ctx.auto_merge_memory
        and not o.agent_error
        and stop["category"] not in ("error", "cancelled")
        and not cancelled
        and o.memory_manager is not None
    ):
        try:
            merged = o.memory_manager.merge_memory(
                cell_tag=cfg.recipe_tag, run_state_dir=cfg.output_dir, solved=o.solved
            )
            if merged:
                ctx.logger.info("memory merged: %s", merged)
        except Exception as exc:
            merge_err = f"memory finalization failed: {type(exc).__name__}: {exc}"
            ctx.logger.error("%s", merge_err)

    result_path: str | None = None
    failed = False
    if spec.finalize_run is not None:
        try:
            res = spec.finalize_run(
                RunFinalizationContext(
                    output_dir=ctx.output_dir,
                    robot_name=spec.name,
                    task_desc=dict(cfg.task_desc),
                    environment_success=o.environment_success,
                    environment_metrics=o.environment_metrics,
                    agent_error=o.agent_error,
                    elapsed_s=elapsed_s,
                    planner=args.planner,
                    model=args.model,
                    reasoning_effort=policy.reasoning_effort,
                    max_turns=policy.max_turns,
                    planner_timeout_s=args.planner_timeout_s,
                    finish_result=dict(o.finish_result)
                    if o.finish_result is not None
                    else None,
                    stats=dict(o.stats),
                    stop_info=o.stop_info,
                    stop_reason=o.stop_reason,
                    cancelled_reason=o.cancelled_reason,
                )
            )
            result_path = str(res) if res else None
        except Exception as exc:
            msg = f"result finalization failed: {type(exc).__name__}: {exc}"
            o.agent_error = f"{o.agent_error}; {msg}" if o.agent_error else msg
            ctx.logger.warning("%s", msg)
            failed = True
    return stop, merge_err, result_path, failed
