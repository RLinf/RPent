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

"""Command-line export of recorded trajectories to training data or tool cases."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path

from rpent.utils.logging import get_logger

logger = get_logger("flywheel")

_TOOL_CASE_EXPORTERS: dict[str, str] = {
    "move_to": "components.tools.flywheel.move_to_cases",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rpent-flywheel",
        description=(
            "Export successful VLA trajectory segments as per-step training data. "
            "Robot type is read from task records; export each robot separately."
        ),
        epilog=(
            "To export tool bad cases for replay evaluation instead, run "
            "`rpent-flywheel tool-cases <tool> --help`."
        ),
    )
    parser.add_argument(
        "--vla",
        action="store_true",
        help="Export only VLA training data. This is the default when omitted.",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="One trajectory directory or a directory containing trajectory runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New output directory for the training dataset and report.json.",
    )
    parser.add_argument(
        "--pattern",
        default="*",
        help="Glob for child directories to search recursively (default: *). "
        "Ignored when input-root contains task.json. Quote shell wildcards.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=10,
        help="Positive window length used only for report counts (default: 10). "
        "Exported frames and tails are unchanged.",
    )
    parser.add_argument(
        "--repo-id",
        default="rpent/vla-sft",
        help="Local LeRobot dataset identifier (default: rpent/vla-sft). "
        "Does not upload data.",
    )
    parser.add_argument(
        "--image-writer-threads",
        type=int,
        default=0,
        help="Image-writing threads shared by all cameras; "
        "0 writes synchronously (default: 0).",
    )
    return parser


def _run_tool_cases(argv: Sequence[str]) -> int:
    """Dispatch ``rpent-flywheel tool-cases <tool>`` to the tool's exporter."""
    available = ", ".join(sorted(_TOOL_CASE_EXPORTERS))
    if not argv or argv[0] in {"-h", "--help"}:
        print(
            "usage: rpent-flywheel tool-cases <tool> [options ...]\n"
            "\n"
            "Export tool bad cases and optional regression samples from recorded trajectories.\n"
            f"Available tools: {available}\n"
            "\n"
            "Run `rpent-flywheel tool-cases <tool> --help` for tool-specific options."
        )
        return 0 if argv else 2

    tool, rest = argv[0], argv[1:]
    module_name = _TOOL_CASE_EXPORTERS.get(tool)
    if module_name is None:
        print(
            f"rpent-flywheel tool-cases: unknown tool {tool!r}; available tools: {available}",
            file=sys.stderr,
        )
        return 2
    module = importlib.import_module(module_name)
    try:
        return int(module.main(rest, prog=f"rpent-flywheel tool-cases {tool}"))
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Export trajectories as VLA training data or tool replay cases."""
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "tool-cases":
        return _run_tool_cases(argv_list[1:])

    args = _parser().parse_args(argv_list)
    try:
        from components.tools.flywheel.export import export_dataset

        report = export_dataset(
            args.input_root,
            args.output_dir,
            pattern=args.pattern,
            horizon=args.horizon,
            repo_id=args.repo_id,
            image_writer_threads=args.image_writer_threads,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "lerobot":
            raise
        logger.error(
            "LeRobot is required for trajectory export. Install the component "
            "with `rpent-install install tool-flywheel`; see the flywheel guide."
        )
        return 1
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    output = Path(report["output_dir"])
    print(f"Trajectories: {report['trajectory_count']}")
    print(f"Exported trajectories: {report['exported_trajectory_count']}")
    print(f"Segments: {report['episode_counts']['train']}")
    print(f"Frames: {report['frame_counts']['train']}")
    print(
        f"Complete windows (horizon={report['horizon']}): "
        f"{report['window_counts']['train']}"
    )
    if report["frame_counts"]["train"]:
        print(f"Dataset: {output / report['dataset_paths']['train']}")
    else:
        logger.warning("No training frames exported; see report.json for exclusions.")
    print(f"Report: {output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
