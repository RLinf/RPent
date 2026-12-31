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

"""Physical agent main CLI entrypoint."""

# `rpent/cli/`
#
# CLI entrypoints for RPent (`main.py`, `dashboard.py`, `runner.py`).
#
# ## Run
#
# `main()` is exposed as the `rpent` console script (see `[project.scripts]`
# in `pyproject.toml`):
#
# ```bash
# rpent --robot <name> --suite <suite> --task 0 --seed 0 [...]
# ```
#
# ## Note
#
# Do not import `rpent.cli` from other `rpent` modules. Nothing else should
# depend on this package.
from __future__ import annotations

import argparse
import queue
import shlex
import signal
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.cli.policy import (
    POLICY_MODES,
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
from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    RunStartedEvent,
)
from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    REASONING_EFFORTS,
    Planner,
    build_planner,
    exploration_handoff,
    resolve_model,
)
from rpent.planner.check import (
    CHECK_PLANNERS,
    EXTERNALLY_CONFIGURED_PLANNERS,
)
from rpent.planner.context.strategy import (
    BUILTIN_CONTEXT_STRATEGIES,
    BaseContextStrategy,
)
from rpent.robots import enumerate_robots, get_robot_spec, open_robot_session
from rpent.robots.runtime import open_robot_runtime
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.mcp_servers import load_mcp_config
from rpent.utils.teardown import GracefulTermination, sigterm_guard

if TYPE_CHECKING:
    from rpent.robots.robot_spec import RobotSpec, RunConfig
    from rpent.tools.human_in_the_loop import HumanInTheLoopInput
    from rpent.tools.toolkit import Toolkit

# The ``rpent`` console script ships with the core wheel, but a run needs the
# planner layer.
_PLANNER_CORE_MODULE = "pydantic_ai"


def _missing_planner_module() -> str | None:
    """Return the planner-layer module this environment lacks, if any.

    Probe it explicitly instead of importing planner modules at module import
    time, so ``--help`` and argument validation work in a core-only environment
    and every planner import stays at its use site. ``pydantic_ai`` is the one
    module every run needs, because ``build_planner`` imports it; an optional
    package (``--tui``, MCP) or a backend that is missing fails at its own
    import, which names it.
    """
    try:
        found = find_spec(_PLANNER_CORE_MODULE) is not None
    except ModuleNotFoundError:
        # A meta-path finder reports a blocked module the same way.
        found = False
    return None if found else _PLANNER_CORE_MODULE


logger = get_logger("agent")


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    known_robots = enumerate_robots()
    known_robots_text = ", ".join(known_robots) if known_robots else "none"
    ap = argparse.ArgumentParser(
        description="RPent: Agentic Infrastructure for the Physical World",
        epilog="To verify the LLM backend before starting a run, use "
        "rpent check-llm (e.g. rpent check-llm --planner api "
        "--model anthropic:claude-opus-4-8).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )

    ap.add_argument(
        "--robot",
        dest="robot_name",
        required=False,
        choices=known_robots,
        help=f"Robot backend. Known robots: {known_robots_text}.",
    )
    ap.add_argument(
        "--env",
        dest="env_name",
        required=False,
        choices=known_robots,
        help=argparse.SUPPRESS,
    )

    # models
    ap.add_argument(
        "--planner",
        default="api",
        choices=[*CHECK_PLANNERS, "flash"],
        help="Planner backend. Online planners use an LLM in the loop; "
        "flash is evaluation-only and replays a plan "
        "from memory, re-localizing each waypoint's anchor.",
    )
    ap.add_argument(
        "--context-strategy",
        choices=BUILTIN_CONTEXT_STRATEGIES,
        default="default",
        help="Context construction strategy: 'default' (planner-managed "
        "conversation history) or 'reconstructed_history' (one Python cell per "
        "turn with structured history rebuilt each turn; defaults: "
        "max_turns=120, code_timeout_s=600s, code_max_calls=32, "
        "reasoning_effort=high, codex_sandbox=read-only).",
    )
    ap.add_argument(
        "--policy-mode",
        choices=POLICY_MODES,
        default="tools",
        help="Policy execution: 'tools' (direct tool calls) or 'code' "
        "(sandboxed Python cells with transactional memo state).",
    )
    ap.add_argument(
        "--no-am",
        action="store_true",
        help="Disable action-model services and tools with --policy-mode code.",
    )
    ap.add_argument(
        "--code-timeout-s",
        type=float,
        default=None,
        help="Per-cell wall-clock timeout in seconds in code policy mode "
        "(pure Python stops at the limit; the deadline includes in-flight "
        "robo.* calls and is checked at robo.* boundaries and before "
        "committing memo. An already-started robo.* call finishes normally or "
        "via its own timeout/external cancel before the cell ends as "
        "timed_out; default: 120, or 600 with --context-strategy "
        "reconstructed_history).",
    )
    ap.add_argument(
        "--code-max-calls",
        type=int,
        default=None,
        help="Maximum robot tool calls per Python cell in code policy mode "
        "(default: 100; 32 with --context-strategy reconstructed_history).",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Model id. For the 'api' planner, prefix the provider "
        "(e.g. anthropic:claude-opus-4-8, google:Argon, "
        "openai:gpt-5.5, openai-chat:glm-5.2). For CLI/SDK planners this "
        "overrides their default model.",
    )
    ap.add_argument(
        "--base-url",
        default=None,
        help=(
            "API base URL, for the 'api' planner only. Overrides "
            "ANTHROPIC_BASE_URL / GEMINI_BASE_URL / OPENAI_BASE_URL. "
            "Other planners use their existing backend configuration; passing this "
            "flag with one of them is an error rather than a silent no-op."
        ),
    )
    ap.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="RPent tool-call budget for the whole task; follow-up input does not "
        "reset it (default: 100; 120 with --context-strategy reconstructed_history).",
    )
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument(
        "--context-window",
        type=int,
        default=None,
        help="Context window override in tokens (api, or codex with "
        "--context-strategy reconstructed_history). Use when the model registry "
        "is missing or inaccurate for your endpoint. With reconstructed_history, "
        "history budget is estimated via UTF-8 bytes // 3 + 1200 tokens/image; "
        "api uses the model's context length when known (falling back to 300000) "
        "and codex defaults to 300000.",
    )
    ap.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        default=None,
        help="Planner reasoning effort; supported levels depend on the backend and model. "
        "Gemini CLI supports up to high. For Gemini CLI and OpenCode, none keeps the CLI configuration. Higher effort may improve "
        "task success rate but increases runtime. Defaults to high for api, "
        "high for --context-strategy reconstructed_history (api, codex), "
        "and none for other CLI/SDK planners.",
    )
    ap.add_argument(
        "--no-images",
        action="store_true",
        help="Omit images from API planner requests. With --policy-mode code, "
        "omit tool images from Python cell replies for every supported planner. "
        "With --context-strategy reconstructed_history, also skip attaching "
        "per-turn observation images. Use for text-only models. The API "
        "planner's read_image then returns the image name with a notice.",
    )
    ap.add_argument(
        "--planner-timeout-s",
        type=int,
        default=None,
        help="Wall-clock cap in seconds for online planner runs. "
        "Default terminal interactive API/Claude sessions are exempt. "
        "Defaults to CODEX_TIMEOUT_S (codex only), GEMINI_CLI_TIMEOUT_S "
        "(gemini_cli only), CELL_TIMEOUT_S, or 1200. With --context-strategy "
        "reconstructed_history, per-turn timeouts default to 180s for api and "
        "300s for codex (overridable via RPENT_TURN_TIMEOUT_S).",
    )
    ap.add_argument(
        "--codex-sandbox",
        choices=CODEX_SANDBOX_CHOICES,
        default=None,
        help="Shell sandbox for the Codex planner (default: full-access; "
        "read-only with --context-strategy reconstructed_history). Ignored by "
        "other planners.",
    )
    ap.add_argument(
        "--claude-code-max-budget-usd",
        type=float,
        default=None,
        help="Spending limit in USD for the claude_code planner. "
        "Defaults to MAX_BUDGET_USD env or 10.",
    )

    ap.add_argument(
        "--mcp-config",
        default=None,
        help="Path to an MCP config YAML file. Its mcp_servers section is "
        "registered on the robot's toolkit for every run.",
    )

    # other config
    ap.add_argument("--output-dir", default=None)
    ap.add_argument(
        "--record-trajectory",
        action="store_true",
        help="Record task, planner, and tool trajectories with api, claude_code, or codex. "
        "Supported environments also record executed actions and VLA predictions. "
        "Action recording is unavailable with --explore.",
    )
    ap.add_argument(
        "--memory-profile",
        choices=["hf", "local"],
        default=None,
        help="Memory profile (default: hf for evaluation, local for exploration).",
    )
    ap.add_argument(
        "--memory-dir",
        default=None,
        help="Local memory root (environment default when omitted).",
    )
    ap.add_argument(
        "--memory-repo",
        default=None,
        help="HF dataset owner/repo or https://huggingface.co/datasets/owner/repo@revision.",
    )
    ap.add_argument(
        "--explore",
        action="store_true",
        help="Enable exploration and memory distillation.",
    )
    ap.add_argument(
        "--dashboard",
        action="store_true",
        help="Start a long-lived local Dashboard Session. Session settings "
        "are read from the CLI.",
    )
    ap.add_argument(
        "--dashboard-host",
        default="127.0.0.1",
        help="Dashboard bind host. Defaults to 127.0.0.1.",
    )
    ap.add_argument(
        "--dashboard-port",
        type=int,
        default=0,
        help="Dashboard port. 0 asks the OS for a free port.",
    )
    ap.add_argument(
        "--dashboard-language",
        choices=["en", "zh-cn"],
        default="en",
        help="Dashboard UI language. 'zh-cn' serves the Chinese "
        "translation; defaults to English.",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging for stdout and the run.log "
        "file. Defaults to INFO when not set.",
    )
    ap.add_argument(
        "--tui",
        "-t",
        action="store_true",
        help="TUI mode: opens an interactive cli session.",
    )
    # Deprecated alias for --tui; hidden from --help. Kept so existing
    # scripts keep working until the flag is removed.
    ap.add_argument(
        "--interactive",
        "-i",
        dest="tui",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    return ap


def _start_continuation_session(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    recipe_tag: str,
    dashboard_events: DashboardEventSink,
    prompt_vars: Mapping[str, Any],
    session_number: int,
    session_max: int,
    context_strategy: str = "default",
    strategy: BaseContextStrategy | None = None,
    codex_sandbox: str | None = None,
    reasoning_effort: str | None = None,
) -> tuple[Planner, str]:
    """Build a fresh planner and task message for an exploration handoff."""
    logger.info("=== handing off to agent %d/%d ===", session_number, session_max)
    planner = build_planner(
        args.planner,
        output_dir=output_dir,
        recipe_tag=recipe_tag,
        robot_name=args.robot_name,
        memory_dir=prompt_vars.get("memory_dir"),
        use_memory=args.policy_mode == "tools",
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        context_window=args.context_window,
        planner_timeout_s=args.planner_timeout_s,
        reasoning_effort=reasoning_effort,
        context_strategy=context_strategy,
        strategy=strategy,
        codex_sandbox=codex_sandbox,
        claude_code_max_budget_usd=args.claude_code_max_budget_usd,
        dashboard_events=dashboard_events,
        no_images=args.no_images,
        interactive=args.tui,
    )
    session_message = handoff_message(
        output_dir,
        session_number,
        session_max,
        robot_name=args.robot_name,
        get_robot_spec_fn=get_robot_spec,
    )
    if prompt_vars.get("initial_user_message"):
        session_message += "\n\nOriginal operator task instruction:\n" + str(
            prompt_vars["initial_user_message"]
        )
    return planner, session_message


@contextmanager
def _bind_cli_session(
    toolkit: Toolkit,
    *,
    operator: HumanInTheLoopInput | None,
    input_queue: queue.Queue[str | None] | None,
) -> Iterator[None]:
    """Bind operator verdict routing for one session and always drain on exit."""
    if operator is not None and input_queue is not None:

        def accept_verdict(verdict: str) -> bool:
            """Request a direct operator verdict and signal EOF to stop the planner."""
            if not toolkit.request_direct_verdict(verdict):
                return False
            logger.info(
                "/%s accepted: stopping actions, then recording the result and exiting.",
                verdict,
            )
            # EOF is a planner control signal, never a model message.
            input_queue.put(None)
            return True

        operator.bind_verdict(accept_verdict)
    try:
        yield
    finally:
        try:
            if operator is not None and input_queue is not None:
                operator.bind_verdict(None)
        finally:
            toolkit.cancel_active_and_wait()


def _run_cli_sessions(
    *,
    args: argparse.Namespace,
    robot_spec: RobotSpec,
    run_config: RunConfig,
    resolved_policy: ResolvedPolicyConfig,
    dashboard_events: DashboardEventSink,
    runtime_kwargs: Mapping[str, Any],
    prompt_vars: Mapping[str, Any],
    output_dir: Path,
    initial_planner: Planner,
    initial_message: str,
    explore_opts: ExplorationOptions,
    operator_input: HumanInTheLoopInput | None,
    input_queue: queue.Queue[str | None] | None,
    outcome: TaskRunOutcome,
) -> None:
    """Execute one or more sequential CLI planner sessions with LIFO teardown."""
    planner = initial_planner
    session_message = initial_message
    dashboard_events.emit(RunStartedEvent())

    try:
        for session_number in range(1, explore_opts.sessions + 1):
            outcome.reset_for_session()
            if session_number > 1:
                planner, session_message = _start_continuation_session(
                    args,
                    output_dir=output_dir,
                    recipe_tag=run_config.recipe_tag,
                    dashboard_events=dashboard_events,
                    prompt_vars=prompt_vars,
                    session_number=session_number,
                    session_max=explore_opts.sessions,
                    context_strategy=resolved_policy.context_strategy,
                    strategy=resolved_policy.strategy,
                    codex_sandbox=resolved_policy.codex_sandbox,
                    reasoning_effort=resolved_policy.reasoning_effort,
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
            session = build_robot_session(
                open_robot_session_fn=open_robot_session,
                robot_name=args.robot_name,
                robot_spec=robot_spec,
                runtime_kwargs=runtime_kwargs,
                dashboard_events=dashboard_events,
                run_config=run_config,
                state_output_dir=state_output_dir,
                explore=explore_opts.explore,
                attempts_per_session=explore_opts.attempts_per_session,
                operator=operator_input,
            )
            handed_off = False
            try:
                toolkit = session.toolkit
                outcome.memory_manager = toolkit.memory
                bind_cm = _bind_cli_session(
                    toolkit,
                    operator=operator_input,
                    input_queue=input_queue,
                )
                session_output_path = Path(state_output_dir)

                def _policy_cm_factory() -> Any:
                    return planner_policy(
                        toolkit,
                        args,
                        session_output_path,
                        session_prompt_vars,
                        policy=resolved_policy,
                    )

                def _on_direct_verdict_error(err: str) -> None:
                    logger.info("Planner stopped after operator verdict: %s", err)

                handed_off = True
                interrupt = run_bound_session(
                    args=args,
                    robot_spec=robot_spec,
                    run_config=run_config,
                    resolved_policy=resolved_policy,
                    session=session,
                    planner=planner,
                    session_message=session_message,
                    outcome=outcome,
                    bind_cm=bind_cm,
                    policy_cm_factory=_policy_cm_factory,
                    input_queue=input_queue,
                    on_direct_verdict_error=_on_direct_verdict_error,
                )
            except BaseException as exc:
                if not handed_off:
                    session.__exit__(type(exc), exc, exc.__traceback__)
                raise

            if interrupt is not None:
                if isinstance(interrupt, GracefulTermination):
                    outcome.record_signal(interrupt.signum)
                    logger.info(
                        "Received signal %d; shutting down gracefully.",
                        interrupt.signum,
                    )
                else:
                    outcome.cancelled_reason = "operator"
                    logger.info("Interrupted by operator.")
                break

            if outcome.task_exception is not None or outcome.solved:
                break
            if outcome.finish_result is not None and (
                outcome.finish_result.get("operator_aborted")
                or outcome.finish_result.get("operator_finished")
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
        logger.info("Received signal %d; shutting down gracefully.", exc.signum)
    except KeyboardInterrupt:
        outcome.cancelled_reason = "operator"
        logger.info("Interrupted by operator.")
    except Exception as exc:
        outcome.record_failure(exc)
        logger.error("EXCEPTION in agent loop: %s", outcome.agent_error)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = _build_argparser()
    help_requested = "-h" in sys.argv or "--help" in sys.argv
    robot_requested = any(
        arg in {"--robot", "--env"} or arg.startswith(("--robot=", "--env="))
        for arg in sys.argv[1:]
    )
    missing_planner = _missing_planner_module()
    if missing_planner is not None and not help_requested:
        print(
            "the rpent CLI needs the planner layer, which this environment does "
            f"not provide (missing {missing_planner!r}); install it with "
            '`pip install "rpent[planner]"`, or run inside the environment '
            "created by `rpent install --robot <name>`",
            file=sys.stderr,
        )
        return 1
    if not enumerate_robots() and (not help_requested or robot_requested):
        print(
            "the rpent CLI found no robot components: robot packages live only "
            "in a source checkout, which an installed wheel does not carry. "
            "From a checkout, build the robot's environment with "
            "`rpent install --robot <name> --venv <venv>` and run "
            "the CLI inside it; RPENT_REPO_ROOT only adds a manual-run path "
            "that no fingerprint or `rpent doctor` check covers",
            file=sys.stderr,
        )
        return 1

    # Two-phase argparse: grab --robot / --env / --dashboard before robot flags.
    early, _ = parser.parse_known_args()
    if early.env_name is not None:
        if early.robot_name is not None:
            parser.error("--robot and --env are aliases; provide only one of them")
        logger.warning("--env is deprecated and will be removed; use --robot instead")
        early.robot_name = early.env_name
    if early.robot_name is None:
        if not help_requested:
            parser.error("--robot is required")
    else:
        try:
            robot_spec = get_robot_spec(early.robot_name)
        except ImportError as exc:
            print(
                f"cannot load robot {early.robot_name!r}: {exc}. Its environment "
                "installs the packages it imports",
                file=sys.stderr,
            )
            return 1
        robot_spec.add_cli_args(parser, use_dashboard=early.dashboard)
    parser.add_argument(
        "-h",
        "--help",
        action="help",
        default=argparse.SUPPRESS,
        help="show this help message and exit",
    )
    args = parser.parse_args()
    args.robot_name = early.robot_name

    try:
        resolved_policy = resolve_policy_options(args, robot_spec)
    except ValueError as exc:
        parser.error(str(exc))
    if "--interactive" in sys.argv or "-i" in sys.argv:
        logger.warning("--interactive is deprecated; use --tui instead")

    human_interactive_exploration = (
        args.explore and robot_spec.supports_human_interactive_exploration
    )
    if args.dashboard and args.tui:
        parser.error("--dashboard and --tui cannot be used together")
    try:
        external_env_dashboard = (
            robot_spec.is_real_robot
            and robot_spec.resolve_dashboard is not None
            and robot_spec.resolve_dashboard(args).get("external_env", False)
        )
    except ValueError as exc:
        parser.error(str(exc))
    if robot_spec.is_real_robot and not (
        human_interactive_exploration
        or external_env_dashboard
        or (args.dashboard and robot_spec.supports_human_interactive_exploration)
    ):
        if args.dashboard or args.tui:
            option = "--dashboard" if args.dashboard else "--tui"
            guidance = "Run in a plain terminal for operator confirmation."
            if robot_spec.supports_human_interactive_exploration:
                guidance += " Alternatively, use --dashboard."
            parser.error(
                f"{option} is not supported for this robot in the current mode. "
                + guidance
            )
        if sys.stdin is None or not sys.stdin.isatty():
            parser.error("This robot requires a TTY for operator confirmation.")

    native_cli = (
        args.tui and args.planner == "api" and not resolved_policy.uses_stateless_loop
    )
    if args.base_url and args.planner in EXTERNALLY_CONFIGURED_PLANNERS:
        parser.error(
            "--base-url applies to the 'api' planner only; "
            f"{args.planner} uses its existing backend configuration instead"
        )
    if args.planner == "flash":
        if args.explore:
            parser.error("Flash Mode is evaluation-only; remove --explore")
        if args.mcp_config is not None:
            parser.error(
                "--mcp-config is not supported with --planner flash; "
                "Flash Mode replays recorded plans without an LLM planner"
            )
        if robot_spec.run_flash is None:
            parser.error(f"Flash Mode is not supported for robot {args.robot_name!r}")
    if args.explore and not robot_spec.supports_exploration:
        detail = (
            " Real-robot exploration requires operator-mediated scene restoration "
            "and feedback support."
            if robot_spec.is_real_robot
            else ""
        )
        parser.error(
            f"--explore is not supported for robot {args.robot_name!r}.{detail}"
        )
    if ExplorationOptions.from_args(args).attempts_per_session < 0:
        parser.error("--explore-attempts-per-session must be nonnegative")
    if human_interactive_exploration and not args.dashboard:
        if sys.stdin is None or not sys.stdin.isatty():
            parser.error(
                "Human-interactive exploration requires a TTY for operator reset/verdict feedback"
            )
    if args.policy_mode == "code":
        if args.memory_dir or args.memory_repo or args.memory_profile:
            policy_label = (
                "Stateless code policy"
                if resolved_policy.uses_stateless_loop
                else "Code policy"
            )
            logger.info(
                "%s runs without task memory; memory options are unused.",
                policy_label,
            )
        args.memory_profile = "local"
        args.memory_dir = None
        args.memory_repo = None
        args.auto_merge_memory = False
        args.model = resolve_model(args.planner, args.model)
        if hasattr(args, "memory_version"):
            args.memory_version = "auto"
    elif args.explore and args.memory_profile == "hf":
        parser.error("--explore cannot be used with --memory-profile hf")
    if args.explore and getattr(args, "explore_sessions", 1) <= 0:
        parser.error("--explore-sessions must be greater than 0")
    args.memory_profile = args.memory_profile or ("local" if args.explore else "hf")
    if args.memory_profile == "hf" and args.memory_dir is not None:
        parser.error("--memory-dir requires --memory-profile local or --explore")
    if args.memory_repo is not None and args.memory_profile == "local":
        parser.error("--memory-repo requires HF evaluation")

    from rpent.memory.loading import prepare_run_memory

    try:
        if args.memory_repo is not None:
            from rpent.memory.source import parse_repo

            parse_repo(args.memory_repo)
        if robot_spec.validate_args is not None:
            robot_spec.validate_args(args)
        args.shared_mcp_servers = load_mcp_config(args.mcp_config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.dashboard:
        from rpent.cli.dashboard import run_dashboard_session

        return run_dashboard_session(args, robot_spec, parser=parser)

    try:
        run_config = configure_policy(
            with_shared_mcp_servers(
                robot_spec.parse_config(args), args.shared_mcp_servers
            ),
            args,
            policy=resolved_policy,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    recipe_tag = run_config.recipe_tag
    output_dir = init_output_dir(run_config.output_dir, verbose=args.verbose)
    logger.info("physical agent cmd: %s", shlex.join([sys.executable, *sys.argv]))

    if args.policy_mode == "tools":
        prepare_run_memory(args, robot_spec, run_config)

    dashboard_events = NullDashboardEventSink()
    prompt_vars = {**run_config.prompt_vars, "output_dir": output_dir}
    prompt_bundle = robot_spec.prompts
    user_msg = prompt_bundle.render("user", variables=prompt_vars)
    planner = build_planner(
        args.planner,
        output_dir=output_dir,
        recipe_tag=recipe_tag,
        robot_name=args.robot_name,
        memory_dir=prompt_vars.get("memory_dir"),
        use_memory=run_config.use_memory,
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
        interactive=args.tui,
        context_strategy=resolved_policy.context_strategy,
        strategy=resolved_policy.strategy,
    )

    explore_opts = ExplorationOptions.from_args(args)
    outcome = TaskRunOutcome()
    t0 = time.time()
    received_signals: list[int] = []
    operator_input: HumanInTheLoopInput | None = None
    if human_interactive_exploration:
        from rpent.tools.human_in_the_loop import HumanInTheLoopInput

        # The native CLI reads between runs, leaving the TTY available to tools.
        operator_input = HumanInTheLoopInput(interactive=args.tui and not native_cli)

    operator_cm: AbstractContextManager[object] = (
        operator_input if operator_input is not None else nullcontext()
    )
    try:
        with sigterm_guard() as received_signals:
            try:
                with operator_cm:
                    input_queue: queue.Queue[str | None] | None = None
                    await_first_prompt: Callable[[], str | None] | None = None
                    if args.tui and not native_cli:
                        from rpent.cli.tui import (
                            start_first_prompt_resolver,
                            start_interactive_reader,
                        )

                        input_queue = queue.Queue()
                        is_stateless = resolved_policy.uses_stateless_loop
                        queued_help = (
                            "Stateless mode accepts only the opening prompt "
                            "(follow-up messages are not supported).\n"
                            "/interrupt or /quit cancels the current run.\n"
                            if is_stateless
                            else (
                                "Messages queue until the current turn completes.\n"
                                "/interrupt [message] stops the current turn, then "
                                "sends queued input (or the supplied message first).\n"
                                if args.planner in EXTERNALLY_CONFIGURED_PLANNERS
                                else ""
                            )
                        )
                        start_interactive_reader(
                            input_queue,
                            first_prompt_default=user_msg,
                            extra_help=queued_help
                            + (operator_input.help_text if operator_input else ""),
                            **(
                                {
                                    "line_handler": operator_input.route_line,
                                    "on_close": operator_input.close,
                                }
                                if operator_input is not None
                                else {}
                            ),
                        )
                        mode_suffix = (
                            f" ({resolved_policy.context_strategy}, {args.planner})"
                            if is_stateless
                            else ""
                        )
                        followup_note = (
                            "Follow-up messages are not supported; use "
                            "/interrupt or /quit to cancel."
                            if is_stateless
                            else "Follow-up messages queue until the turn "
                            "completes; use /interrupt [message] to interrupt "
                            "and send ahead of the queue."
                        )
                        logger.info(
                            "interactive mode on%s: the built-in task is "
                            "pre-filled — edit it and press Enter, submit it as-is, "
                            "or clear it to type your own. %s /help for commands.",
                            mode_suffix,
                            followup_note,
                        )
                        await_first_prompt = start_first_prompt_resolver(input_queue)

                    runtime = None
                    try:
                        with open_robot_runtime(
                            robot_spec, args, output_dir, dashboard_events
                        ) as runtime:
                            runtime_kwargs = runtime.resources
                            if robot_spec.prepare_prompt_vars is not None:
                                prompt_vars = {
                                    **prompt_vars,
                                    **robot_spec.prepare_prompt_vars(
                                        args, run_config, runtime_kwargs
                                    ),
                                }
                                user_msg = prompt_bundle.render(
                                    "user", variables=prompt_vars
                                )
                            first_user_msg: str | None = user_msg
                            if await_first_prompt is not None:
                                first_user_msg = await_first_prompt()
                                if first_user_msg is None:
                                    logger.info(
                                        "no task entered; ending session before start."
                                    )

                            t0 = time.time()
                            if first_user_msg is not None:
                                if human_interactive_exploration:
                                    prompt_vars = {
                                        **prompt_vars,
                                        "initial_user_message": first_user_msg,
                                    }
                                _run_cli_sessions(
                                    args=args,
                                    robot_spec=robot_spec,
                                    run_config=run_config,
                                    resolved_policy=resolved_policy,
                                    dashboard_events=dashboard_events,
                                    runtime_kwargs=runtime_kwargs,
                                    prompt_vars=prompt_vars,
                                    output_dir=Path(output_dir),
                                    initial_planner=planner,
                                    initial_message=first_user_msg,
                                    explore_opts=explore_opts,
                                    operator_input=operator_input,
                                    input_queue=input_queue,
                                    outcome=outcome,
                                )
                    finally:
                        if runtime is not None:
                            outcome.record_runtime_errors(runtime)
            except GracefulTermination as exc:
                outcome.record_signal(exc.signum)
                logger.info("Received signal %d; shutting down gracefully.", exc.signum)
            except KeyboardInterrupt:
                outcome.record_signal(signal.SIGINT)
                logger.info("Interrupted by operator; shutting down gracefully.")

            if received_signals and outcome.received_signal is None:
                outcome.record_signal(received_signals[-1])

            category = "unknown"
            try:
                outcome.end_capture()
                elapsed = time.time() - t0

                transcript_path = write_transcript(
                    output_dir=Path(output_dir),
                    run_config=run_config,
                    args=args,
                    resolved_policy=resolved_policy,
                    elapsed_s=elapsed,
                    outcome=outcome,
                    logger=logger,
                    include_error=True,
                )
                logger.info("elapsed: %.1fs", elapsed)
                logger.info(
                    "usage: in=%s out=%s tool_calls=%s",
                    outcome.stats.get("total_input_tokens", "?"),
                    outcome.stats.get("total_output_tokens", "?"),
                    outcome.stats.get("tool_calls", "?"),
                )
                logger.info("transcript: %s", transcript_path)

                result_path, _ = finalize_run_result(
                    robot_spec=robot_spec,
                    output_dir=Path(output_dir),
                    run_config=run_config,
                    args=args,
                    resolved_policy=resolved_policy,
                    elapsed_s=elapsed,
                    outcome=outcome,
                    logger=logger,
                )
                if result_path:
                    logger.info("run result: %s", result_path)

                stop_outcome = resolve_task_outcome(outcome)
                category = stop_outcome["category"]
                if category in ("error", "cancelled") and not outcome.agent_error:
                    logger.info("Planner stopped: %s", stop_outcome["reason"])

                merge_err = merge_exploration_memory(
                    explore=explore_opts.explore,
                    auto_merge_memory=explore_opts.auto_merge_memory,
                    run_config=run_config,
                    outcome=outcome,
                    stop_outcome=stop_outcome,
                    logger=logger,
                )
                if merge_err:
                    outcome.agent_error = merge_err
            except GracefulTermination as exc:
                outcome.record_signal(exc.signum)
                logger.info(
                    "Received signal %d during finalization; exiting.", exc.signum
                )
            except KeyboardInterrupt:
                outcome.record_signal(signal.SIGINT)
                logger.info("Interrupted by operator during finalization; exiting.")
    finally:
        if outcome.recipe_path:
            logger.info("recipe: %s", outcome.recipe_path)
        elif args.policy_mode == "tools":
            logger.info("recipe: not written (cell unsolved)")

    if outcome.received_signal is not None:
        return 128 + outcome.received_signal
    if category == "error":
        return 1
    if category == "cancelled" and not (
        outcome.finish_result is not None
        and outcome.finish_result.get("operator_aborted")
    ):
        return 1
    return 1 if outcome.agent_error or outcome.cancelled_reason else 0


if __name__ == "__main__":
    sys.exit(main())
