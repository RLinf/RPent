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

from rpent.cli.tool_eval import available_eval_tools, load_eval_spec
from rpent.install.require import MissingComponentError


def _print_uninstalled_help() -> int:
    """Describe ``rpent-tool-cases`` when ``components/`` is not shipped."""
    print(
        "usage: rpent-tool-cases <tool> [options ...]\n"
        "\n"
        "Export tool bad cases and optional regression samples from recorded\n"
        "trajectories. Tool evaluation specs live in\n"
        "`components/tools/<tool>/eval_spec.py`, which this core-only wheel does\n"
        "not ship; install a tool component from an RPent checkout with\n"
        "`./rpent-install.sh install tool-<name>`."
    )
    return 0


def _print_top_help(available: tuple[str, ...]) -> int:
    """Print top-level ``rpent-tool-cases`` usage and discovered tool names."""
    tools_text = ", ".join(available) if available else "(none found)"
    print(
        "usage: rpent-tool-cases <tool> [options ...]\n"
        "\n"
        "Export tool bad cases and optional regression samples from recorded\n"
        "trajectories.\n"
        f"Available tools: {tools_text}\n"
        "\n"
        "Run `rpent-tool-cases <tool> --help` for tool-specific export options."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve ``components.tools.<tool>.eval_spec`` and export tool cases."""
    args = list(sys.argv[1:] if argv is None else argv)
    available = available_eval_tools()

    if not args or args[0] in {"-h", "--help"}:
        if available is None:
            _print_uninstalled_help()
        else:
            _print_top_help(available)
        return 0 if args else 2

    tool, rest = args[0], args[1:]
    if not tool.isidentifier() or tool.startswith("_"):
        print(f"rpent-tool-cases: invalid tool name {tool!r}", file=sys.stderr)
        return 2

    if available is not None and tool not in available:
        choices = ", ".join(available) or "(none)"
        print(
            f"rpent-tool-cases: unknown tool {tool!r}; available tools: {choices}",
            file=sys.stderr,
        )
        return 2

    help_mode = "-h" in rest or "--help" in rest
    try:
        spec = load_eval_spec(tool, help_mode=help_mode)
    except MissingComponentError as exc:
        print(exc, file=sys.stderr)
        return 1
    if spec is None:
        return _print_uninstalled_help()

    if spec.export_cases is None:
        print(
            f"rpent-tool-cases: tool {tool!r} does not define a case exporter",
            file=sys.stderr,
        )
        return 2

    parser = argparse.ArgumentParser(
        prog=f"rpent-tool-cases {tool}",
        description=f"Export evaluation cases for {spec.tool_name}.",
    )
    if spec.add_export_args is not None:
        spec.add_export_args(parser)
    parsed = parser.parse_args(rest)

    try:
        summary = spec.export_cases(parsed)
    except (OSError, ValueError) as exc:
        print(f"rpent-tool-cases: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
