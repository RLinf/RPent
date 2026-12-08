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

"""Entry point for the ``rpent-tool-eval`` console script."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import pkgutil
import sys
from collections.abc import Sequence
from pathlib import Path

from rpent.evaluation.runner import ToolEvalRunner
from rpent.install.require import MissingComponentError, require


def _available_eval_tools() -> tuple[str, ...] | None:
    """Return tool names under ``components/tools/`` with ``eval_spec.py``, or ``None`` if absent."""
    try:
        import components.tools as tools_pkg
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "components":
            raise
        return None
    found: list[str] = []
    for info in pkgutil.iter_modules(tools_pkg.__path__):
        if not info.ispkg or info.name.startswith("_"):
            continue
        if (
            importlib.util.find_spec(f"components.tools.{info.name}.eval_spec")
            is not None
        ):
            found.append(info.name)
    return tuple(sorted(found))


def _print_uninstalled_help() -> int:
    """Describe ``rpent-tool-eval`` when ``components/`` is not shipped."""
    print(
        "usage: rpent-tool-eval <tool> [options ...]\n"
        "       rpent-tool-eval --cases <bundle.json> [options ...]\n"
        "\n"
        "Evaluate a generic RPent tool against exported trajectory replay bundles.\n"
        "Tool evaluation specs live in `components/tools/<tool>/eval_spec.py`, which this\n"
        "core-only wheel does not ship; install a tool component from an RPent\n"
        "checkout with `./rpent-install.sh install tool-<name>`."
    )
    return 0


def _print_top_help(available: tuple[str, ...]) -> int:
    """Print top-level ``rpent-tool-eval`` usage and discovered tool names."""
    tools_text = ", ".join(available) if available else "(none found)"
    print(
        "usage: rpent-tool-eval <tool> [options ...]\n"
        "       rpent-tool-eval --cases <bundle.json> [options ...]\n"
        "\n"
        "Evaluate a generic RPent tool directly against a robot environment.\n"
        f"Available tools: {tools_text}\n"
        "\n"
        "Run `rpent-tool-eval <tool> --help` for tool-specific options."
    )
    return 0


def _infer_tool_from_cases(argv: Sequence[str]) -> tuple[str | None, Path | None]:
    """Infer ``(tool_name, missing_cases_path)`` from ``--cases <bundle.json>``."""
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--cases", type=Path, default=None)
    known, _ = probe.parse_known_args(list(argv))
    if known.cases is None:
        return None, None
    if not known.cases.is_file():
        return None, known.cases
    try:
        raw = json.loads(known.cases.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    tool_name = raw.get("tool_name") if isinstance(raw, dict) else None
    return (tool_name if isinstance(tool_name, str) and tool_name else None), None


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve ``components.tools.<tool>.eval_spec:get_eval_spec`` and run ``ToolEvalRunner``."""
    args = list(sys.argv[1:] if argv is None else argv)
    available = _available_eval_tools()

    if not args or args[0] in {"-h", "--help"}:
        if available is None:
            _print_uninstalled_help()
        else:
            _print_top_help(available)
        return 0 if args else 2

    if args[0].startswith("-"):
        inferred, missing_cases = _infer_tool_from_cases(args)
        if missing_cases is not None:
            print(
                f"rpent-tool-eval: cases file not found: {missing_cases}",
                file=sys.stderr,
            )
            return 2
        if inferred is None:
            print(
                "rpent-tool-eval: expected a tool name (e.g. `rpent-tool-eval move_to --cases ...`) "
                "or a replay bundle `--cases <bundle.json>` containing `tool_name`",
                file=sys.stderr,
            )
            return 2
        tool, rest = inferred, args
    else:
        tool, rest = args[0], args[1:]

    if not tool.isidentifier() or tool.startswith("_"):
        print(f"rpent-tool-eval: invalid tool name {tool!r}", file=sys.stderr)
        return 2

    if available is not None and tool not in available:
        choices = ", ".join(available) or "(none)"
        print(
            f"rpent-tool-eval: unknown tool {tool!r}; available eval tools: {choices}",
            file=sys.stderr,
        )
        return 2

    module_name = f"components.tools.{tool}.eval_spec"
    component_name = f"tool-{tool}"
    prog = f"rpent-tool-eval {tool}"

    if "-h" in rest or "--help" in rest:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] != "components":
                raise
            return _print_uninstalled_help()
        return ToolEvalRunner(module.get_eval_spec()).run(rest, prog=prog)

    try:
        module = require(component_name, module_name)
    except MissingComponentError as exc:
        print(exc, file=sys.stderr)
        return 1
    return ToolEvalRunner(module.get_eval_spec()).run(rest, prog=prog)


if __name__ == "__main__":
    sys.exit(main())
