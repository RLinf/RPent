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
# CLI entrypoints for RPent (currently just `main.py`).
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
# Do not import `rpent.cli` from other `rpent` modules. `main.py` pulls in
# `rpent.planner`, `rpent.robots`, `rpent.utils`, `rpent.dashboard`, and
# `rpent.tools`, so importing the CLI back into any of them would create an
# import cycle. Nothing else should depend on this package.
from __future__ import annotations

import argparse
import queue
import shlex
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from rpent.dashboard.events import (
    NullDashboardEventSink,
    RunStartedEvent,
)
from rpent.evaluation import (
    RunFinalizationContext,
    verdict_fields,
    write_json_atomic,
)
from rpent.install.snapshot import finish_run_manifest, start_run_manifest
from rpent.memory import MemoryManager
from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    REASONING_EFFORTS,
    build_planner,
    is_recoverable_agent_error,
)
from rpent.planner.check import (
    CHECK_PLANNERS,
    EXTERNALLY_CONFIGURED_PLANNERS,
)
from rpent.robots import RunConfig, enumerate_robots, get_robot_spec, get_toolkit
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.mcp_servers import (
    McpServerSpec,
    load_mcp_config,
    merge_mcp_servers,
)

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
# API agent transcript serialization
# ---------------------------------------------------------------------------


def _strip_images(value):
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


def _serialize_messages(messages: list[dict]) -> list[dict]:
    """Strip inline image payloads from messages before writing the transcript."""
    return [
        {
            **{k: v for k, v in m.items() if k != "content"},
            "content": _strip_images(m.get("content")),
        }
        for m in messages
    ]


def _read_solved(toolkit) -> bool | None:
    """Return the toolkit's environment verdict, or None when it has none.

    A toolkit that reports a three-state outcome (for example, an episode whose
    success is graded externally) keeps ``None`` unjudged instead of letting
    ``bool`` turn it into a task failure.
    """
    solved_fn = getattr(toolkit, "solved", None)
    if not callable(solved_fn):
        return None
    verdict = solved_fn()
    return None if verdict is None else bool(verdict)


def _exit_code(accepted: bool | None, *, agent_error: str | None = None) -> int:
    """Map a run verdict to the exit status: 0 accepted, 1 rejected, 75 none.

    75 tells the caller the run completed without a verdict and may be retried.
    A planner failure without a verdict is not that: the command itself failed.
    """
    if accepted is None:
        return 1 if agent_error else 75
    return 0 if accepted else 1


def _close_unstarted_run(
    output_dir: Path,
    robot_name: str,
    *,
    args: argparse.Namespace,
    task_desc: dict,
    error: str,
) -> None:
    """Close the run record a setup failure would otherwise leave open.

    The record is the entry point of the run directory; a reader must see that
    this run ended in a failure rather than a still-running process. The
    planner never ran, so the failure is not an agent error: the record keeps
    the reason in ``error`` and reports no verdict, and it names the parameters
    the user actually passed rather than placeholders.
    """
    context = RunFinalizationContext(
        output_dir=Path(output_dir),
        robot_name=robot_name,
        task_desc=dict(task_desc),
        environment_success=None,
        agent_error=None,
        elapsed_s=0.0,
        planner=args.planner,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_turns=args.max_turns,
        planner_timeout_s=args.planner_timeout_s,
        finish_result=None,
        stats={},
    )
    try:
        finish_run_manifest(
            output_dir,
            artifacts={},
            verdict=verdict_fields(context),
            error=error,
        )
    except Exception as exc:  # the original setup failure is what matters
        logger.error("cannot close the interrupted run record: %s", exc)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    known_robots = enumerate_robots()
    known_robots_text = ", ".join(known_robots) if known_robots else "none"
    ap = argparse.ArgumentParser(
        description="RPent: Agentic Infrastructure for the Physical World",
        epilog="To verify the LLM backend before starting a run, use "
        "rpent-check-llm (e.g. rpent-check-llm --planner api "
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
        help="Deprecated alias for --robot; use --robot instead.",
    )

    # models
    ap.add_argument(
        "--planner",
        default="api",
        choices=[*CHECK_PLANNERS, "flash"],
        help="Planner backend. Online planners use an LLM in the loop; "
        "flash is evaluation-only and replays a plan from memory, re-localizing "
        "each waypoint's anchor.",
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
            "ANTHROPIC_BASE_URL / GEMINI_BASE_URL / OPENAI_BASE_URL. Other planners use "
            "their existing backend configuration; passing this flag with "
            "one of them is an error rather than a silent no-op."
        ),
    )
    ap.add_argument(
        "--max-turns",
        type=int,
        default=100,
        help="RPent tool-call budget for the whole task; follow-up input does not reset it.",
    )
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        default="none",
        help="Planner reasoning effort; supported levels depend on the backend and model. "
        "Gemini CLI supports up to high. For Gemini CLI and OpenCode, none keeps the CLI configuration. Higher effort may improve "
        "task success rate but increases runtime. Defaults to high for api "
        "and none for CLI/SDK planners.",
    )
    ap.add_argument(
        "--no-images",
        action="store_true",
        help="Never send image bytes to the model (api planner only). "
        "Use for text-only models that reject image input "
        "(e.g. 400 \"message type 'image_url' is not supported\"); "
        "read_image then returns the image name instead, with a notice.",
    )
    ap.add_argument(
        "--planner-timeout-s",
        type=int,
        default=None,
        help="Wall-clock cap for online planner runs. "
        "Terminal interactive API/Claude sessions are exempt. "
        "Defaults to CODEX_TIMEOUT_S (codex only), GEMINI_CLI_TIMEOUT_S "
        "(gemini_cli only), CELL_TIMEOUT_S, or 1200.",
    )
    ap.add_argument(
        "--codex-sandbox",
        choices=CODEX_SANDBOX_CHOICES,
        default="full-access",
        help="Shell sandbox for the Codex planner. Ignored by other planners.",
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


def _handoff_message(
    output_dir,
    session_number: int,
    session_max: int,
    *,
    robot_name: str,
) -> str:
    """Build the opening message for a continuation session."""
    attempts_dir = Path(output_dir) / "attempts"
    prior = (
        sorted(p.name for p in attempts_dir.glob("attempt_*_failed.json"))
        if attempts_dir.is_dir()
        else []
    )
    spec = get_robot_spec(robot_name)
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


def _with_shared_mcp_servers(
    run_config: RunConfig,
    shared_servers: tuple[McpServerSpec, ...],
) -> RunConfig:
    """Merge shared MCP servers into a robot's run config.

    The shared config applies to every robot, so the CLI adds its servers
    after the robot's own ``parse_config``. Duplicate names are rejected: a
    robot must not silently shadow a server from the shared config.
    """
    if not shared_servers:
        return run_config
    return replace(
        run_config,
        mcp_servers=merge_mcp_servers(run_config.mcp_servers, shared_servers),
    )


def _start_continuation_session(
    args,
    *,
    output_dir,
    recipe_tag,
    dashboard_events,
    prompt_bundle,
    prompt_vars,
    session_number: int,
    session_max: int,
):
    """Build a fresh planner and prompts for an exploration handoff."""
    logger.info("=== handing off to agent %d/%d ===", session_number, session_max)
    planner = build_planner(
        args.planner,
        output_dir=output_dir,
        recipe_tag=recipe_tag,
        robot_name=args.robot_name,
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        planner_timeout_s=args.planner_timeout_s,
        reasoning_effort=args.reasoning_effort,
        codex_sandbox=args.codex_sandbox,
        claude_code_max_budget_usd=args.claude_code_max_budget_usd,
        dashboard_events=dashboard_events,
        no_images=args.no_images,
        interactive=args.tui,
    )
    system_prompt = prompt_bundle.render(
        "system",
        variables={
            **prompt_vars,
            "session_number": session_number,
            "session_max": session_max,
        },
    )
    session_message = _handoff_message(
        output_dir,
        session_number,
        session_max,
        robot_name=args.robot_name,
    )
    if prompt_vars.get("initial_user_message"):
        session_message += "\n\nOriginal operator task instruction:\n" + str(
            prompt_vars["initial_user_message"]
        )
    return planner, system_prompt, session_message


def main() -> int:
    parser = _build_argparser()
    help_requested = "-h" in sys.argv or "--help" in sys.argv
    robot_requested = any(
        arg in {"--robot", "--env"} or arg.startswith(("--robot=", "--env="))
        for arg in sys.argv[1:]
    )
    # A run needs the planner layer; report it before argument validation runs:
    # a core-only install also discovers no robots, so ``--robot <name>`` would
    # otherwise fail the empty choice list instead of explaining what to
    # install. ``--help`` stays available because it never needs a robot.
    missing_planner = _missing_planner_module()
    if missing_planner is not None and not help_requested:
        print(
            "the rpent CLI needs the planner layer, which this environment does "
            f"not provide (missing {missing_planner!r}); install it with "
            '`pip install "rpent[planner]"`, or run inside the environment '
            "rpent-install created for the robot",
            file=sys.stderr,
        )
        return 1
    # The planner layer can be installed into a wheel-only environment too, and
    # ``robots/`` still comes only from a checkout. Report that the same way:
    # ``--robot <name>`` (including ``--robot <name> --help``) would otherwise
    # fail the empty choice list.
    if not enumerate_robots() and (not help_requested or robot_requested):
        print(
            "the rpent CLI found no robot components: robot packages live only "
            "in a source checkout, which an installed wheel does not carry. "
            "From a checkout, build the robot's environment with "
            "`./rpent-install.sh install robot-<name> --venv <venv>` and run "
            "the CLI inside it; RPENT_REPO_ROOT only adds a manual-run path "
            "that no fingerprint or `doctor` check covers",
            file=sys.stderr,
        )
        return 1
    # Two-phase argparse: first grab --robot / --env / --dashboard so we know
    # which robot's flags to add and whether to make its required flags optional.
    early, _ = parser.parse_known_args()
    parser.set_defaults(reasoning_effort="high" if early.planner == "api" else "none")

    # --env is a deprecated alias for --robot; resolve it before loading the spec.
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
    native_cli = args.tui and args.planner == "api"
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
    if args.explore and getattr(args, "explore_attempts_per_session", 0) < 0:
        parser.error("--explore-attempts-per-session must be nonnegative")
    if human_interactive_exploration and not args.dashboard:
        if sys.stdin is None or not sys.stdin.isatty():
            parser.error(
                "Human-interactive exploration requires a TTY for operator reset/verdict feedback"
            )
    if args.explore and args.memory_profile == "hf":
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
        run_config = _with_shared_mcp_servers(
            robot_spec.parse_config(args), args.shared_mcp_servers
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    recipe_tag = run_config.recipe_tag
    output_dir = run_config.output_dir
    prompt_vars = run_config.prompt_vars
    task_desc = run_config.task_desc

    robot_name = args.robot_name

    # Memory sync resolves the model and may download a corpus. It runs before
    # the run directory is claimed so a failure leaves the directory free for
    # the next attempt, and the run record names the resolved model.
    prepare_run_memory(args, robot_spec, run_config)

    # mkdir + logging wiring (robot-side already picked the path).
    output_dir = init_output_dir(output_dir, verbose=args.verbose)
    try:
        start_run_manifest(
            output_dir,
            robot=robot_spec.name,
            planner=args.planner,
            model=args.model,
            task=task_desc,
        )
    except FileExistsError as exc:
        parser.error(str(exc))
    logger.info("physical agent cmd: %s", shlex.join([sys.executable, *sys.argv]))

    dashboard_events = NullDashboardEventSink()

    try:
        planner = build_planner(
            args.planner,
            output_dir=output_dir,
            recipe_tag=recipe_tag,
            robot_name=robot_name,
            memory_dir=prompt_vars.get("memory_dir"),
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            planner_timeout_s=args.planner_timeout_s,
            reasoning_effort=args.reasoning_effort,
            codex_sandbox=args.codex_sandbox,
            claude_code_max_budget_usd=args.claude_code_max_budget_usd,
            dashboard_events=dashboard_events,
            no_images=args.no_images,
            interactive=args.tui,
        )
        prompt_bundle = robot_spec.prompts
        prompt_vars = {**prompt_vars, "output_dir": output_dir}
        user_msg = prompt_bundle.render(
            "user",
            variables=prompt_vars,
        )
    except BaseException as exc:
        _close_unstarted_run(
            output_dir,
            robot_name,
            args=args,
            task_desc=task_desc,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    operator_input = None
    input_queue: "queue.Queue[str | None] | None" = None
    await_first_prompt: "Callable[[], str | None] | None" = None
    try:
        if human_interactive_exploration:
            from rpent.tools.human_in_the_loop import HumanInTheLoopInput

            # The native CLI reads between runs, leaving the TTY available to tools.
            operator_input = HumanInTheLoopInput(
                interactive=args.tui and not native_cli
            )
        if args.tui and not native_cli:
            from rpent.cli.tui import (
                start_first_prompt_resolver,
                start_interactive_reader,
            )

            input_queue = queue.Queue()
            queued_help = (
                "Messages queue until the current turn completes.\n"
                "/interrupt [message] stops the current turn, then sends queued input "
                "(or the supplied message first).\n"
                if args.planner in EXTERNALLY_CONFIGURED_PLANNERS
                else ""
            )
            # Pre-fill the first prompt with the rendered default task (editable
            # preset);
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
            logger.info(
                "interactive mode on: the built-in task is pre-filled — "
                "edit it and press Enter, submit it as-is, or clear it to "
                "type your own. Follow-up messages queue until the turn completes; "
                "use /interrupt [message] to interrupt and send ahead of the queue. "
                "/help for commands."
            )
            # Resolve the opening prompt on a background thread so the user can type
            # it while the (slow) env/VLA servers boot below.
            await_first_prompt = start_first_prompt_resolver(input_queue)
    except BaseException as exc:
        # The operator interface owns the terminal until the agent loop closes
        # it; a failure before that loop leaves run.json open and the terminal
        # in raw mode.
        if operator_input is not None:
            operator_input.close()
        _close_unstarted_run(
            output_dir,
            robot_name,
            args=args,
            task_desc=task_desc,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    # --- initialise robot runtime --------------------------------------------
    try:
        daemons, runtime_kwargs = robot_spec.init_runtime(
            args,
            output_dir,
            dashboard_events,
            None,
        )
        try:
            # Render the system prompt after the runtime so a robot can report the
            # capabilities of the connected task, not only the requested options.
            if robot_spec.prepare_prompt_vars is not None:
                prompt_vars = {
                    **prompt_vars,
                    **robot_spec.prepare_prompt_vars(args, run_config, runtime_kwargs),
                }
                # ``prepare_prompt_vars`` may add variables the user prompt reads, so
                # re-render it once the connected runtime has reported its capabilities.
                # The interactive reader keeps the earlier render, which is only the
                # editable default.
                user_msg = prompt_bundle.render("user", variables=prompt_vars)
            system_prompt = prompt_bundle.render("system", variables=prompt_vars)
        except BaseException:
            # The agent-loop ``finally`` below stops the daemons. A prompt or hook
            # failure happens before it and must not leak the runtime.
            for daemon in daemons:
                daemon.stop()
            raise
    except BaseException as exc:
        if operator_input is not None:
            operator_input.close()
        _close_unstarted_run(
            output_dir,
            robot_name,
            args=args,
            task_desc=task_desc,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    # --- agent loop --------------------------------------------------------
    t0 = time.time()
    finish_result, messages, agent_error = None, [], None
    stats: dict = {}
    first_user_msg: str | None = user_msg
    # Exploration may hand off between independent planner contexts.
    sessions = max(1, int(getattr(args, "explore_sessions", 1) or 1))
    if not getattr(args, "explore", False):
        sessions = 1
    recipe_path = ""
    solved = False
    environment_success: bool | None = None
    environment_metrics: dict = {}
    memory_manager: MemoryManager | None = None
    collects_verdict = robot_spec.collects_verdict(args.planner)
    try:
        if await_first_prompt is not None:
            # Block until the opening prompt typed during startup is ready.
            first_user_msg = await_first_prompt()
            if first_user_msg is None:
                logger.info("no task entered; ending session before start.")
        if human_interactive_exploration:
            prompt_vars = {**prompt_vars, "initial_user_message": first_user_msg}
        if first_user_msg is not None:
            dashboard_events.emit(RunStartedEvent())
        session_msg = first_user_msg
        for session_number in range(1, sessions + 1):
            if session_msg is None:
                break
            environment_success, environment_metrics = None, {}
            if session_number > 1:
                planner, system_prompt, session_msg = _start_continuation_session(
                    args,
                    output_dir=output_dir,
                    recipe_tag=recipe_tag,
                    dashboard_events=dashboard_events,
                    prompt_bundle=prompt_bundle,
                    prompt_vars=prompt_vars,
                    session_number=session_number,
                    session_max=sessions,
                )
            state_output_dir = output_dir
            if getattr(args, "explore", False):
                state_output_dir = (
                    output_dir / "sessions" / f"session_{session_number:03d}"
                )
            if getattr(robot_spec, "supports_exploration", False):
                toolkit = get_toolkit(
                    robot_name,
                    runtime_kwargs=runtime_kwargs,
                    dashboard_events=dashboard_events,
                    config=run_config,
                    mode="exploration" if args.explore else "evaluation",
                    attempts_per_session=getattr(
                        args, "explore_attempts_per_session", 0
                    ),
                    state_output_dir=state_output_dir,
                    **(
                        {"operator_input": operator_input}
                        if operator_input is not None
                        else {}
                    ),
                )
            else:
                toolkit = get_toolkit(
                    robot_name,
                    runtime_kwargs=runtime_kwargs,
                    dashboard_events=dashboard_events,
                    config=run_config,
                )
            memory_manager = toolkit.memory
            if operator_input is not None and input_queue is not None:

                def accept_verdict(verdict: str, active_toolkit=toolkit) -> bool:
                    if not active_toolkit.request_direct_verdict(verdict):
                        return False
                    logger.info(
                        "/%s accepted: stopping actions, then recording the result and exiting.",
                        verdict,
                    )
                    # EOF is a planner control signal, never a model message.
                    input_queue.put(None)
                    return True

                operator_input.bind_verdict(accept_verdict)
            from rpent.session.planner_capture import (
                end_planner_task,
                start_planner_task,
                task_config_snapshot,
            )

            task_state = None
            result = None
            finish_result = None
            environment_success = None
            try:
                if args.record_trajectory and args.planner != "flash":
                    task_state = start_planner_task(
                        toolkit.state,
                        instruction=session_msg,
                        config=task_config_snapshot(vars(args), run_config),
                    )
                result = planner.solve(
                    system_prompt=system_prompt,
                    user_message=session_msg,
                    toolkit=toolkit,
                    max_turns=args.max_turns,
                    input_queue=input_queue,
                )
                finish_result = result.finish_result
                messages += result.messages
                stats = result.stats
                agent_error = result.error
                if getattr(toolkit, "direct_verdict_requested", False):
                    finish_result = toolkit.finalize_direct_verdict()
                    if agent_error:
                        logger.info(
                            "Planner stopped after operator verdict: %s", agent_error
                        )
                        stats["planner_error_at_operator_verdict"] = agent_error
            finally:
                if operator_input is not None and input_queue is not None:
                    operator_input.bind_verdict(None)
                try:
                    if collects_verdict:
                        # A tool may still be moving the robot; quiesce before
                        # reading the verdict and collecting metrics.
                        toolkit.cancel_active_and_wait()
                        environment_success = _read_solved(toolkit)
                        solved = environment_success is True
                        write_recipe = getattr(toolkit, "write_recipe", None)
                        if (
                            robot_spec.supports_exploration
                            and solved
                            and callable(write_recipe)
                        ):
                            recipe_path = write_recipe(recipe_tag) or recipe_path
                        if robot_spec.finalize_run is not None:
                            environment_metrics = toolkit.evaluation_metrics(
                                success=environment_success
                            )
                finally:
                    try:
                        toolkit.close()
                    finally:
                        end_planner_task(
                            task_state,
                            result,
                            finish_result=finish_result,
                            environment_success=environment_success,
                            exception=sys.exc_info()[1],
                        )
            if (
                solved
                or (finish_result or {}).get("operator_aborted")
                or (finish_result or {}).get("operator_finished")
            ):
                break
            if agent_error:
                if (
                    getattr(args, "explore", False)
                    and session_number < sessions
                    and is_recoverable_agent_error(agent_error)
                ):
                    logger.warning(
                        "session %d/%d ended with %s; continuing with a fresh handoff",
                        session_number,
                        sessions,
                        agent_error,
                    )
                    continue
                break
    except KeyboardInterrupt:
        agent_error = "Interrupted by operator."
        logger.info("%s", agent_error)
    except Exception as exc:
        agent_error = f"{type(exc).__name__}: {exc}"
        logger.error("EXCEPTION in agent loop: %s", agent_error)
    finally:
        if operator_input is not None:
            operator_input.close()
        if recipe_path:
            logger.info("recipe: %s", recipe_path)
        else:
            logger.info("recipe: not written (cell unsolved)")
        for d in daemons:
            d.stop()

    elapsed = time.time() - t0
    context = RunFinalizationContext(
        output_dir=Path(output_dir),
        robot_name=robot_name,
        task_desc=dict(task_desc),
        environment_success=environment_success,
        environment_metrics=environment_metrics,
        agent_error=agent_error,
        elapsed_s=elapsed,
        planner=args.planner,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_turns=args.max_turns,
        planner_timeout_s=args.planner_timeout_s,
        finish_result=dict(finish_result) if finish_result is not None else None,
        stats=dict(stats),
        # ``truth_source`` names who established the verdict, so it stays unset
        # when the run produced none (such as a real-robot run nobody judged).
        truth_source=(
            robot_spec.truth_source
            if collects_verdict and environment_success is not None
            else None
        ),
    )

    # Artifact failures leave the verdict unchanged but make the command fail:
    # the run is not reproducible from what it wrote. They are recorded in
    # ``artifact_error`` so ``error`` keeps naming the agent-side failure the
    # verdict was derived from.
    command_failed = False
    artifact_error: str | None = None

    transcript_path = Path(output_dir) / "transcript.json"
    transcript_written = False
    try:
        write_json_atomic(
            transcript_path,
            {
                "recipe_tag": recipe_tag,
                **task_desc,
                "model": args.model,
                "elapsed_s": round(elapsed, 1),
                "finish": finish_result,
                "error": agent_error,
                "environment_success": environment_success,
                **verdict_fields(context),
                "stats": stats,
                "messages": _serialize_messages(messages),
            },
            default=str,
        )
        transcript_written = True
    except Exception as exc:
        # Record the failure and keep finalizing: the result artifact and the
        # run manifest still describe what the episode did.
        command_failed = True
        artifact_error = f"transcript write failed: {type(exc).__name__}: {exc}"
        logger.error("%s", artifact_error)

    logger.info("elapsed: %.1fs", elapsed)
    logger.info(
        "usage: in=%s out=%s tool_calls=%s",
        stats.get("total_input_tokens", "?"),
        stats.get("total_output_tokens", "?"),
        stats.get("tool_calls", "?"),
    )
    if not command_failed:
        logger.info("transcript: %s", transcript_path)

    result_path: Path | str | None = None
    if robot_spec.finalize_run is not None:
        try:
            result_path = robot_spec.finalize_run(context)
            if result_path:
                logger.info("run result: %s", result_path)
        except Exception as exc:
            message = f"result finalization failed: {type(exc).__name__}: {exc}"
            artifact_error = (
                f"{artifact_error}; {message}" if artifact_error else message
            )
            command_failed = True
            logger.error("%s", message)

    # Publish exploration artifacts into the corpus after the session loop.
    if (
        getattr(args, "explore", False)
        and getattr(args, "auto_merge_memory", False)
        and not agent_error
        and not (finish_result or {}).get("operator_aborted")
        and memory_manager is not None
    ):
        try:
            merge_result = memory_manager.merge_memory(
                cell_tag=run_config.recipe_tag,
                run_state_dir=run_config.output_dir,
                solved=solved,
            )
            if merge_result:
                logger.info("memory merged: %s", merge_result)
        except Exception as exc:
            message = f"memory finalization failed: {type(exc).__name__}: {exc}"
            artifact_error = (
                f"{artifact_error}; {message}" if artifact_error else message
            )
            command_failed = True
            logger.error("%s", message)

    try:
        finish_run_manifest(
            output_dir,
            artifacts={
                "transcript": transcript_path if transcript_written else None,
                "result": result_path,
                "recipe": recipe_path,
            },
            verdict=verdict_fields(context),
            error=agent_error,
            artifact_error=artifact_error,
        )
    except Exception as exc:
        command_failed = True
        logger.error("run manifest update failed: %s", exc)

    if getattr(args, "explore", False):
        # Exploration publishes a corpus; its session outcome is not a verdict,
        # but a run whose artifacts failed is still a failed command.
        return 1 if agent_error or command_failed else 0
    if command_failed:
        return 1
    return _exit_code(context.accepted, agent_error=agent_error)


if __name__ == "__main__":
    sys.exit(main())
