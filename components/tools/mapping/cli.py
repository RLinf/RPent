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

"""Command-line entry point for offline mapping preparation and templates."""

from __future__ import annotations

import argparse
import importlib.resources
import json
import logging
import math
from pathlib import Path

from rpent.utils.logging import get_logger

logger = get_logger("mapping")

_TEMPLATE_FILES = {
    "stereo": "stereo.yaml",
    "rtabmap": "rtabmap_rgbd.ini",
}


def init_template(
    *,
    kind: str,
    output: Path,
    rgbd: Path | None = None,
    prepared: Path | None = None,
    local_transform: list[float] | None = None,
) -> Path:
    """Write a packaged mapping template, optionally populated for an RGB-D dataset.

    Args:
        kind: Template kind, either ``"stereo"`` or ``"rtabmap"``.
        output: New file path to write. Fails if it already exists.
        rgbd: Optional RGB-D directory used to populate ``rtabmap.ini`` paths.
        prepared: Optional ``prepare-stereo`` output directory whose
            ``stereo.json`` supplies ``local_transform``.
        local_transform: Optional six finite floats (``x y z roll pitch yaw``
            in meters and radians) for ``localTransform`` in ``rtabmap.ini``.

    Returns:
        The written output path.
    """
    if kind not in _TEMPLATE_FILES:
        raise ValueError(f"Unsupported template kind: {kind}")
    if kind == "stereo" and any(
        value is not None for value in (rgbd, prepared, local_transform)
    ):
        raise ValueError(
            "--rgbd, --prepared, and --local-transform apply only to --kind rtabmap"
        )
    if prepared is not None and local_transform is not None:
        raise ValueError("Choose --prepared or --local-transform, not both")

    output = output.expanduser()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output}")

    text = (
        importlib.resources.files("components.tools.mapping")
        .joinpath(_TEMPLATE_FILES[kind])
        .read_text(encoding="utf-8")
    )

    if kind == "rtabmap":
        replacements: dict[str, str] = {}
        if rgbd is not None:
            rgbd_dir = rgbd.expanduser().resolve()
            work_dir = output.resolve().parent
            replacements[r"Rtabmap\WorkingDirectory="] = str(work_dir)
            replacements["calibrationName="] = str(rgbd_dir / "camera.yaml")
            replacements[r"RGBDImages\path_rgb="] = str(rgbd_dir / "rgb")
            replacements[r"RGBDImages\path_depth="] = str(rgbd_dir / "depth")

        pose_str: str | None = None
        if prepared is not None:
            meta_path = prepared.expanduser().resolve() / "stereo.json"
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict) or not isinstance(
                metadata.get("local_transform"), str
            ):
                raise ValueError(f"Missing string local_transform in {meta_path}")
            pose_str = metadata["local_transform"].strip()
            if not pose_str:
                raise ValueError(f"Empty local_transform in {meta_path}")
        elif local_transform is not None:
            if len(local_transform) != 6 or not all(
                math.isfinite(value) for value in local_transform
            ):
                raise ValueError(
                    "local_transform must contain six finite values "
                    "(x y z roll pitch yaw)"
                )
            pose_str = " ".join(map(str, local_transform))

        if pose_str is not None:
            replacements["localTransform="] = pose_str

        if replacements:
            lines = []
            for line in text.splitlines():
                for prefix, value in replacements.items():
                    if line.startswith(prefix):
                        line = f"{prefix}{value}"
                        break
                lines.append(line)
            text = "\n".join(lines) + "\n"

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    logger.info("Wrote %s template to %s", kind, output)
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rpent-mapping",
        description=(
            "Prepare stereo datasets for RAFT-Stereo, convert flow to RGB-D, "
            "refine depth, and initialize calibration or RTAB-Map configuration files."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser(
        "prepare-stereo",
        help="Rectify stereo images or side-by-side video for RAFT-Stereo.",
    )
    prep.add_argument("--input", dest="source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--calibration", type=Path, required=True)
    prep.add_argument(
        "--camera-pose",
        type=float,
        nargs=6,
        required=True,
        help=(
            "Measured left camera mounting pose relative to the robot: "
            "x y z in meters, mechanical roll pitch yaw in degrees"
        ),
    )
    timing = prep.add_mutually_exclusive_group()
    timing.add_argument("--fps", type=float)
    timing.add_argument("--timestamps-from-names", action="store_true")
    prep.add_argument("--step", type=int, default=1)

    conv = subparsers.add_parser(
        "raft-to-rgbd",
        help="Convert RAFT-Stereo flow files to aligned millimeter RGB-D.",
    )
    conv.add_argument("--input", dest="source", type=Path, required=True)
    conv.add_argument("--flow-dir", type=Path, required=True)
    conv.add_argument("--output", type=Path, required=True)

    refine = subparsers.add_parser(
        "refine-depth",
        help="Refine aligned RGB-D depth with LingBot-Depth on a CUDA GPU.",
    )
    refine.add_argument(
        "--input",
        dest="source",
        type=Path,
        required=True,
        help="RGB-D directory containing rgb/, depth/ (uint16 mm), and camera.yaml.",
    )
    refine.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New RGB-D directory outside the input directory.",
    )
    refine.add_argument(
        "--model",
        default="robbyant/lingbot-depth-pretrain-vitl-14-v0.5",
        help="Local model.pt path or Hugging Face model ID (default: %(default)s).",
    )

    tmpl = subparsers.add_parser(
        "init-template",
        help="Write packaged stereo.yaml or rtabmap.ini configuration files.",
    )
    tmpl.add_argument(
        "--kind",
        choices=("stereo", "rtabmap"),
        required=True,
        help="Template to write: stereo calibration or RTAB-Map INI.",
    )
    tmpl.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New destination file path.",
    )
    tmpl.add_argument(
        "--rgbd",
        type=Path,
        help="RGB-D directory to populate paths in rtabmap.ini.",
    )
    pose_group = tmpl.add_mutually_exclusive_group()
    pose_group.add_argument(
        "--prepared",
        type=Path,
        help="prepare-stereo output directory supplying local_transform.",
    )
    pose_group.add_argument(
        "--local-transform",
        type=float,
        nargs=6,
        help="Camera mounting pose for rtabmap.ini (x y z roll pitch yaw, m/rad).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run an offline mapping subcommand."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "prepare-stereo":
            from components.tools.mapping.prepare_stereo import prepare_stereo

            prepare_stereo(
                source=args.source,
                output=args.output,
                calibration=args.calibration,
                camera_pose=args.camera_pose,
                fps=args.fps,
                timestamps_from_names=args.timestamps_from_names,
                step=args.step,
            )
        elif args.command == "raft-to-rgbd":
            from components.tools.mapping.raft_to_rgbd import convert_depth

            convert_depth(
                source=args.source,
                flow_dir=args.flow_dir,
                output=args.output,
            )
        elif args.command == "refine-depth":
            from components.tools.mapping.refine_depth import refine_depth

            refine_depth(source=args.source, output=args.output, model=args.model)
        elif args.command == "init-template":
            init_template(
                kind=args.kind,
                output=args.output,
                rgbd=args.rgbd,
                prepared=args.prepared,
                local_transform=args.local_transform,
            )
    except ModuleNotFoundError as exc:
        if args.command == "refine-depth" and (exc.name or "").split(".")[0] in {
            "cv2",
            "mdm",
            "torch",
            "xformers",
        }:
            logger.error(
                "Missing %s for LingBot-Depth. Install it separately with "
                "`./rpent-install.sh install tool-mapping_lingbot "
                "--venv .venv-mapping-lingbot`.",
                exc.name,
            )
            return 1
        if exc.name not in {"cv2", "scipy"}:
            raise
        logger.error(
            "Missing %s for `rpent-mapping %s`. Install the component with "
            "`./rpent-install.sh install tool-mapping --venv .venv-mapping`.",
            exc.name,
            args.command,
        )
        return 1
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
