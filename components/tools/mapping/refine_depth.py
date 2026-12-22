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

"""Refine aligned metric RGB-D frames with LingBot-Depth for RTAB-Map."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from rpent.install.require import require
from rpent.utils.logging import get_logger

logger = get_logger(__name__)


def _read_camera(path: Path) -> tuple[tuple[int, int], np.ndarray]:
    # OpenCV writes a nonstandard YAML directive and an optional matrix tag.
    try:
        text = path.read_text(encoding="utf-8").removeprefix("%YAML:1.0")
        camera = yaml.safe_load(text.replace("!!opencv-matrix", ""))
        width, height = camera["image_width"], camera["image_height"]
        matrix = camera["camera_matrix"]
        intrinsics = np.asarray(matrix["data"], dtype=np.float32).reshape(3, 3)
    except (yaml.YAMLError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid camera calibration in {path}: {exc}") from exc
    if not all(type(size) is int and size > 0 for size in (width, height)):
        raise ValueError(f"Expected positive integer image dimensions in {path}")
    if (
        matrix.get("rows", 3) != 3
        or matrix.get("cols", 3) != 3
        or not np.isfinite(intrinsics).all()
        or intrinsics[0, 0] <= 0
        or intrinsics[1, 1] <= 0
        or not np.array_equal(intrinsics[2], [0, 0, 1])
    ):
        raise ValueError(f"Expected a valid 3x3 camera_matrix in {path}")
    intrinsics[0] /= width
    intrinsics[1] /= height
    return (height, width), intrinsics


def _load_refiner(
    model: str, intrinsics: np.ndarray
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    torch = require("tool-mapping_lingbot", "torch")
    # The encoder otherwise suppresses this import error until the first frame.
    require("tool-mapping_lingbot", "xformers.ops")
    mdm = require("tool-mapping_lingbot", "mdm.model.v2")

    if not torch.cuda.is_available():
        raise ValueError("LingBot-Depth requires an available CUDA GPU")
    checkpoint = Path(model).expanduser()
    if checkpoint.suffix == ".pt" or checkpoint.is_absolute():
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Expected a LingBot-Depth checkpoint: {checkpoint}"
            )
        model = str(checkpoint)
    network = mdm.MDMModel.from_pretrained(model).to("cuda").eval()
    camera = torch.as_tensor(intrinsics, device="cuda").unsqueeze(0)

    def infer(rgb: np.ndarray, meters: np.ndarray) -> np.ndarray:
        image = torch.as_tensor(rgb, device="cuda").permute(2, 0, 1).unsqueeze(0)
        depth = torch.as_tensor(meters, device="cuda")
        result = network.infer(image, depth_in=depth, intrinsics=camera)
        return result["depth"].squeeze(0).cpu().numpy()

    return infer


def refine_depth(*, source: Path, output: Path, model: str) -> None:
    """Refine depth while preserving RGB frames, timestamps and calibration.

    Args:
        source: Aligned RGB-D directory with uint16 millimeter depth PNGs.
        output: New RGB-D directory outside the source tree.
        model: Local LingBot-Depth checkpoint or Hugging Face model ID.
    """
    import cv2

    source = source.expanduser().resolve()
    output = output.expanduser()
    if output.resolve().is_relative_to(source):
        raise ValueError("Output must be outside the input directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    names = sorted(p.name for p in (source / "rgb").glob("*.png"))
    if not names or set(names) != {p.name for p in (source / "depth").glob("*.png")}:
        raise ValueError("Expected matching, nonempty PNG filenames in rgb/ and depth/")
    shape, intrinsics = _read_camera(source / "camera.yaml")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete dataset, even if inference fails partway through.
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        for side in ("rgb", "depth"):
            (dest / side).mkdir()
        shutil.copyfile(source / "camera.yaml", dest / "camera.yaml")
        infer = None
        for index, name in enumerate(names, 1):
            rgb_path = source / "rgb" / name
            bgr = cv2.imread(str(rgb_path), cv2.IMREAD_UNCHANGED)
            depth = cv2.imread(str(source / "depth" / name), cv2.IMREAD_UNCHANGED)
            if (
                bgr is None
                or bgr.dtype != np.uint8
                or bgr.shape not in {(*shape, 3), (*shape, 4)}
            ):
                raise ValueError(
                    f"Expected uint8 RGB or RGBA of size {shape} for {name}"
                )
            if depth is None or depth.dtype != np.uint16 or depth.shape != shape:
                raise ValueError(f"Expected uint16 depth of shape {shape} for {name}")
            if infer is None:
                infer = _load_refiner(model, intrinsics)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            meters = infer(rgb, depth.astype(np.float32) / 1000)
            if meters.shape != shape:
                raise ValueError(
                    f"Expected depth shape {shape} for {name}, got {meters.shape}"
                )
            valid = np.isfinite(meters) & (meters > 0) & (meters <= 65.535)
            refined = np.rint(np.where(valid, meters, 0) * 1000).astype(np.uint16)
            if not refined.any():
                raise ValueError(f"No representable metric depth for {name}")
            if not cv2.imwrite(str(dest / "depth" / name), refined):
                raise OSError(f"Cannot write depth for {name}")
            shutil.copyfile(rgb_path, dest / "rgb" / name)
            if index % 100 == 0:
                logger.info("Refined %d/%d frames", index, len(names))
        dest.rename(output)
    logger.info("Refined %d RGB-D pairs into %s", len(names), output)
