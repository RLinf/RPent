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
import pkgutil
import sys
from collections.abc import Sequence
from pathlib import Path

from rpent.install.require import MissingComponentError, require
from rpent.utils.logging import get_logger

logger = get_logger("flywheel")


def _discover_tool_case_exporters() -> dict[str, str]:
    """Discover ``<tool>_cases.py`` exporter modules shipped alongside flywheel."""
    import components.tools.flywheel as flywheel_pkg

    exporters: dict[str, str] = {}
    for info in pkgutil.iter_modules(flywheel_pkg.__path__):
        if info.ispkg or info.name.startswith("_") or not info.name.endswith("_cases"):
            continue
        tool_name = info.name.removesuffix("_cases")
        if tool_name:
            exporters[tool_name] = f"components.tools.flywheel.{info.name}"
    return exporters


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rpent-flywheel",
        description="Export VLA training frames or API planner turns for VLM training.",
        epilog=(
            "To export tool bad cases for replay evaluation instead, run "
            "`rpent-flywheel tool-cases <tool> --help`."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--vla",
        action="store_true",
        help="Export VLA training data (default).",
    )
    mode.add_argument(
        "--vlm",
        action="store_true",
        help="Export API planner turns from environment-confirmed successes to samples.jsonl.",
    )
    parser.add_argument(
        "--include-unsuccessful",
        action="store_true",
        help="Also export VLM turns from episodes with failed or unknown environment outcomes (VLM only).",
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
        default=None,
        help="Positive window length used only for report counts (VLA only, default: 10). "
        "Exported frames and tails are unchanged.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Local LeRobot dataset identifier (VLA only, default: rpent/vla-sft). "
        "Does not upload data.",
    )
    parser.add_argument(
        "--image-writer-threads",
        type=int,
        default=None,
        help="Image-writing threads shared by all cameras; "
        "0 writes synchronously (VLA only, default: 0).",
    )
    return parser


def _run_tool_cases(argv: Sequence[str]) -> int:
    """Dispatch ``rpent-flywheel tool-cases <tool>`` to the tool's exporter."""
    exporters = _discover_tool_case_exporters()
    available = ", ".join(sorted(exporters))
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
    module_name = exporters.get(tool)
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
    """Export trajectories as VLA/VLM training data or tool replay cases."""
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "tool-cases":
        return _run_tool_cases(argv_list[1:])

    parser = _parser()
    args = parser.parse_args(argv_list)
    if args.include_unsuccessful and not args.vlm:
        parser.error("--include-unsuccessful requires --vlm")
    vla_only = [
        flag
        for flag, value in (
            ("--horizon", args.horizon),
            ("--repo-id", args.repo_id),
            ("--image-writer-threads", args.image_writer_threads),
        )
        if value is not None
    ]
    if args.vlm and vla_only:
        parser.error(f"{', '.join(vla_only)} cannot be used with --vlm")
    try:
        from components.tools.flywheel.export import export_dataset, export_vlm_samples

        if args.vlm:
            report = export_vlm_samples(
                args.input_root,
                args.output_dir,
                pattern=args.pattern,
                include_unsuccessful=args.include_unsuccessful,
            )
            print(
                f"Episodes: {report['episode_count']} read, {report['selected_episode_count']} selected, {report['exported_episode_count']} exported"
            )
            print(f"Turns read: {report['turn_count']}")
            print(f"Samples: {report['sample_count']}")
            print(f"Unique images: {report['image_count']}")
            print(f"Excluded turns: {len(report['excluded'])}")
            print(f"Report: {args.output_dir / 'report.json'}")
            return 0
        require("tool-flywheel", "lerobot")
        vla_kwargs = {
            name: value
            for name, value in (
                ("horizon", args.horizon),
                ("repo_id", args.repo_id),
                ("image_writer_threads", args.image_writer_threads),
            )
            if value is not None
        }
        report = export_dataset(
            args.input_root,
            args.output_dir,
            pattern=args.pattern,
            **vla_kwargs,
        )
    except (MissingComponentError, OSError, ValueError) as exc:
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
