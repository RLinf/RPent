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
import struct
from pathlib import Path

from rpent.install.require import MissingComponentError, require
from rpent.utils.logging import get_logger

logger = get_logger("mapping")

_TEMPLATE_FILES = {
    "stereo": "stereo.yaml",
    "rtabmap": "rtabmap_rgbd.ini",
}


def _ini_path(path: Path) -> str:
    """Encode one path as a scalar for RTAB-Map's Qt INI reader."""
    text = str(path)
    if not text.isascii() or not text.isprintable():
        # Qt 5 and 6 use different default codecs but both read escaped UTF-16.
        units = struct.iter_unpack(">H", text.encode("utf-16-be"))
        return '"' + "".join(f"\\x{unit:04x}" for (unit,) in units) + '"'
    if text.endswith(" ") or any(char in text for char in ',;="\\'):
        return json.dumps(text)
    return text


def _prepared_transform(prepared: Path) -> str:
    path = prepared.expanduser().resolve() / "stereo.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        pose = metadata["local_transform"]
        if not isinstance(pose, str):
            raise ValueError("expected a string")
        values = pose.split()
        if len(values) != 6 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError("expected six finite numbers")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid local_transform in {path}: {exc}") from exc
    # prepare-stereo has already corrected the rotation and converted it to radians.
    return " ".join(values)


def init_template(
    *,
    kind: str,
    output: Path,
    rgbd: Path | None = None,
    prepared: Path | None = None,
    camera_pose: list[float] | None = None,
) -> Path:
    """Write a packaged mapping template, optionally populated for an RGB-D dataset.

    Args:
        kind: Template kind, either ``"stereo"`` or ``"rtabmap"``.
        output: New file path to write. Fails if it already exists.
        rgbd: Optional RGB-D directory used to populate ``rtabmap.ini`` paths.
        prepared: Optional ``prepare-stereo`` output directory whose
            ``stereo.json`` supplies ``local_transform``.
        camera_pose: Camera mounting pose in the robot frame, with x/y/z
            in meters and roll/pitch/yaw in degrees.

    Returns:
        The written output path.
    """
    if kind not in _TEMPLATE_FILES:
        raise ValueError(f"Unsupported template kind: {kind}")
    if kind == "stereo" and any(
        value is not None for value in (rgbd, prepared, camera_pose)
    ):
        raise ValueError(
            "--rgbd, --prepared, and --camera-pose apply only to --kind rtabmap"
        )
    if prepared is not None and camera_pose is not None:
        raise ValueError("Choose --prepared or --camera-pose, not both")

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
            replacements[r"Rtabmap\WorkingDirectory="] = _ini_path(work_dir)
            replacements["calibrationName="] = _ini_path(rgbd_dir / "camera.yaml")
            replacements[r"RGBDImages\path_rgb="] = _ini_path(rgbd_dir / "rgb")
            replacements[r"RGBDImages\path_depth="] = _ini_path(rgbd_dir / "depth")

        if prepared is not None:
            replacements["localTransform="] = _prepared_transform(prepared)
        elif camera_pose is not None:
            if len(camera_pose) != 6 or not all(map(math.isfinite, camera_pose)):
                raise ValueError("--camera-pose requires six finite values")
            angles = [math.radians(angle) for angle in camera_pose[3:]]
            replacements["localTransform="] = " ".join(
                map(str, [*camera_pose[:3], *angles])
            )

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
    pose_fields = ("X", "Y", "Z", "ROLL", "PITCH", "YAW")
    prep.add_argument(
        "--camera-pose",
        metavar=pose_fields,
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
        "--camera-pose",
        type=float,
        nargs=6,
        metavar=pose_fields,
        help="Camera mounting pose in the robot frame: x y z in meters, "
        "mechanical roll pitch yaw in degrees.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run an offline mapping subcommand."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "prepare-stereo":
            require("tool-mapping", "cv2")
            require("tool-mapping", "scipy")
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
            require("tool-mapping", "cv2")
            from components.tools.mapping.raft_to_rgbd import convert_depth

            convert_depth(
                source=args.source,
                flow_dir=args.flow_dir,
                output=args.output,
            )
        elif args.command == "refine-depth":
            require("tool-mapping_lingbot", "cv2")
            from components.tools.mapping.refine_depth import refine_depth

            refine_depth(source=args.source, output=args.output, model=args.model)
        elif args.command == "init-template":
            init_template(
                kind=args.kind,
                output=args.output,
                rgbd=args.rgbd,
                prepared=args.prepared,
                camera_pose=args.camera_pose,
            )
    except (MissingComponentError, OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
