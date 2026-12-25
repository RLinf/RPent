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

"""Entry point for the ``rpent-tool-eval`` console script and tool-spec discovery."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import pkgutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rpent import tools
from rpent.evaluation import (
    EvalInfrastructureError,
    ToolEvalSpec,
    load_replay_bundle,
    run_tool_eval,
)
from rpent.robots import get_robot_spec


def available_eval_tools() -> tuple[str, ...]:
    """List core tools that provide an evaluation spec."""
    found: list[str] = []
    for info in pkgutil.iter_modules(tools.__path__):
        if not info.ispkg or info.name.startswith("_"):
            continue
        if importlib.util.find_spec(f"rpent.tools.{info.name}.eval_spec") is not None:
            found.append(info.name)
    return tuple(sorted(found))


def load_eval_spec(tool: str) -> ToolEvalSpec:
    """Load the evaluation spec for a discovered tool."""
    module = importlib.import_module(f"rpent.tools.{tool}.eval_spec")
    return module.get_eval_spec()


def _print_help(available: tuple[str, ...]) -> None:
    tools_text = ", ".join(available) if available else "(none found)"
    print(
        "usage: rpent-tool-eval <tool> --cases <bundle.json> [options ...]\n"
        "\n"
        "Evaluate a shared RPent tool directly against a robot environment.\n"
        f"Available tools: {tools_text}\n"
        "\n"
        "Run `rpent-tool-eval <tool> --help` for tool-specific options."
    )


def _run_spec(tool: str, spec: ToolEvalSpec, argv: Sequence[str]) -> int:
    """Parse CLI arguments for ``spec`` and execute :func:`run_tool_eval`."""
    argv_list = list(argv)
    help_mode = "-h" in argv_list or "--help" in argv_list

    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--robot", default=None)
    probe.add_argument("--cases", type=Path, default=None)
    known, _ = probe.parse_known_args(argv_list)

    bundle = None
    if known.cases is not None:
        if known.cases.is_file():
            try:
                bundle = load_replay_bundle(known.cases, expected_tool=spec.tool_name)
            except (OSError, ValueError) as exc:
                if not help_mode:
                    print(f"rpent-tool-eval: {exc}", file=sys.stderr)
                    return 2
        elif not help_mode:
            print(
                f"rpent-tool-eval: cases file not found: {known.cases}",
                file=sys.stderr,
            )
            return 2

    if bundle is not None and known.robot is not None and known.robot != bundle.robot:
        print(
            f"rpent-tool-eval: --robot {known.robot!r} does not match bundle robot "
            f"{bundle.robot!r}",
            file=sys.stderr,
        )
        return 2

    robot_name = known.robot or (bundle.robot if bundle is not None else None)

    parser = argparse.ArgumentParser(
        prog=f"rpent-tool-eval {tool}", description=spec.description
    )
    parser.add_argument(
        "--cases",
        type=Path,
        required=True,
        help=f"Replay bundle JSON exported by `rpent-tool-cases {spec.tool_name}`.",
    )
    parser.add_argument(
        "--robot",
        default=bundle.robot if bundle is not None else None,
        help="Optional robot name check (inferred automatically from --cases).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path for the full evaluation report JSON.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="Directory to keep runtime logs and artifacts for this run. "
        "Defaults to a temporary directory removed on exit.",
    )
    if spec.add_run_args is not None:
        spec.add_run_args(parser)

    if robot_name is None:
        parser.parse_args(argv_list)
        return 2

    try:
        robot_spec = get_robot_spec(robot_name)
    except ValueError as exc:
        print(f"rpent-tool-eval: {exc}", file=sys.stderr)
        return 2

    robot_spec.add_cli_args(parser, True)
    args = parser.parse_args(argv_list)

    assert bundle is not None, "--cases must supply a valid replay bundle"
    try:
        if args.output is not None and args.output.is_dir():
            print(
                f"rpent-tool-eval: --output requires a file path, got directory {args.output}",
                file=sys.stderr,
            )
            return 2
        if (
            args.log_dir is not None
            and args.log_dir.exists()
            and not args.log_dir.is_dir()
        ):
            print(
                f"rpent-tool-eval: --log-dir requires a directory, got {args.log_dir}",
                file=sys.stderr,
            )
            return 2
        report = run_tool_eval(
            spec,
            bundle,
            robot_spec=robot_spec,
            args=args,
            log_dir=args.log_dir,
            output_path=args.output,
        )
    except (EvalInfrastructureError, OSError, ValueError) as exc:
        print(f"rpent-tool-eval: {exc}", file=sys.stderr)
        return 1

    summary = {
        "tool": report.tool_name,
        "robot": robot_name,
        "total": report.total,
        "succeeded": report.succeeded,
        "failed": report.failed,
        "success_rate": round(report.success_rate, 4),
        "failure_breakdown": report.failure_breakdown,
        "metrics_summary": report.metrics_summary,
        "by_tag": report.by_tag,
    }
    print(json.dumps(summary, indent=2))
    return 0


def dispatch_tool_command(
    argv: Sequence[str] | None,
    *,
    prog: str,
    print_help: Callable[[tuple[str, ...]], None],
    run: Callable[[str, ToolEvalSpec, Sequence[str]], int],
) -> int:
    """Resolve a tool and pass its spec and remaining arguments to the selected command."""
    args = list(sys.argv[1:] if argv is None else argv)
    available = available_eval_tools()

    if not args or args[0] in {"-h", "--help"}:
        print_help(available)
        return 0 if args else 2

    tool, rest = args[0], args[1:]
    if not tool.isidentifier() or tool.startswith("_"):
        print(f"{prog}: invalid tool name {tool!r}", file=sys.stderr)
        return 2

    if tool not in available:
        choices = ", ".join(available) or "(none)"
        print(
            f"{prog}: unknown tool {tool!r}; available tools: {choices}",
            file=sys.stderr,
        )
        return 2

    spec = load_eval_spec(tool)
    try:
        return run(tool, spec, rest)
    except ModuleNotFoundError as exc:
        if exc.name != "robots":
            raise
        print(
            f"{prog}: no robot packages found. From an RPent source checkout, run "
            "`./rpent-install.sh install robot-<name> --venv <venv>` and use that "
            "environment for this command.",
            file=sys.stderr,
        )
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run a tool evaluation against an exported replay bundle."""
    return dispatch_tool_command(
        argv, prog="rpent-tool-eval", print_help=_print_help, run=_run_spec
    )


if __name__ == "__main__":
    sys.exit(main())
