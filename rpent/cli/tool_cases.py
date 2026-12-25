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

"""Entry point for the ``rpent-tool-cases`` console script."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from rpent.cli.tool_eval import dispatch_tool_command
from rpent.evaluation import ToolEvalSpec, add_replay_export_args, export_replay_cases


def _print_help(available: tuple[str, ...]) -> None:
    tools_text = ", ".join(available) if available else "(none found)"
    print(
        "usage: rpent-tool-cases <tool> [options ...]\n"
        "\n"
        "Export tool bad cases and optional regression samples from recorded\n"
        "trajectories.\n"
        f"Available tools: {tools_text}\n"
        "\n"
        "Run `rpent-tool-cases <tool> --help` for export options."
    )


def _export(tool: str, spec: ToolEvalSpec, argv: Sequence[str]) -> int:
    if spec.classify_call is None:
        print(
            f"rpent-tool-cases: tool {tool!r} does not define a case exporter",
            file=sys.stderr,
        )
        return 2

    parser = argparse.ArgumentParser(
        prog=f"rpent-tool-cases {tool}",
        description=f"Export evaluation cases for {spec.tool_name}.",
    )
    add_replay_export_args(parser)
    parsed = parser.parse_args(argv)

    try:
        summary = export_replay_cases(
            parsed.inputs,
            parsed.output,
            spec=spec,
            pattern=parsed.pattern,
            robot=parsed.robot,
            good_sample=parsed.good_sample,
            seed=parsed.seed,
        )
    except (OSError, ValueError) as exc:
        print(f"rpent-tool-cases: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Export evaluation cases from recorded tool calls."""
    return dispatch_tool_command(
        argv, prog="rpent-tool-cases", print_help=_print_help, run=_export
    )


if __name__ == "__main__":
    sys.exit(main())
