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

"""Shared RPC server owning one FastSAM-x + SigLIP2-base perception frontend.

Run manually with::

    RPENT_FASTSAM_CHECKPOINT=/path/to/FastSAM-x.pt \\
    RPENT_SIGLIP2_CHECKPOINT=/path/to/siglip2-base-patch16-224 \\
        .venv-fast-perception/bin/python -m components.models.fast_perception.server \\
        --transport http --host 127.0.0.1 --port 8120
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import threading
import zlib
from typing import Any

import numpy as np
from PIL import Image

from components.models.fast_perception.frontend import (
    DEFAULT_ALLOWED_CATEGORIES,
    FastPerceptionConfig,
    FastRegionFrontend,
    resolve_default_checkpoints,
)
from rpent.install import require
from rpent.utils.logging import get_logger
from rpent.utils.rpc import RpcFacade

logger = get_logger("fast_perception_server")


def encode_rgb_png(rgb: np.ndarray) -> str:
    """Fast lossless PNG encoding for an HxWx3 uint8 RGB frame."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
        buf, format="PNG", compress_level=1
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_rgb_png(encoded: str) -> np.ndarray:
    """Decode base64 PNG back into a contiguous HxWx3 uint8 RGB ndarray."""
    raw = base64.b64decode(encoded.encode("ascii"))
    return np.ascontiguousarray(
        np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    )


def encode_bool_mask(mask: np.ndarray) -> dict[str, Any]:
    """Lossless compact encoding of a 2D boolean mask (packbits + zlib + base64)."""
    arr = np.ascontiguousarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D boolean mask, got shape {arr.shape}")
    packed = np.packbits(arr.reshape(-1), bitorder="little")
    compressed = zlib.compress(packed.tobytes(), level=1)
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "b64": base64.b64encode(compressed).decode("ascii"),
    }


def decode_bool_mask(
    payload: dict[str, Any],
    *,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode and validate a packed 2D boolean mask back to an HxW bool ndarray."""
    if not isinstance(payload, dict) or "shape" not in payload or "b64" not in payload:
        raise ValueError("bool mask payload must be a dict with 'shape' and 'b64'")
    shape = payload["shape"]
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in shape
        )
    ):
        raise ValueError(f"bool mask shape must be two positive ints, got {shape!r}")
    h, w = shape[0], shape[1]
    if expected_shape is not None and (h, w) != expected_shape:
        raise ValueError(
            f"bool mask shape {(h, w)} differs from expected shape {expected_shape}"
        )
    b64_data = payload["b64"]
    if not isinstance(b64_data, str):
        raise ValueError("bool mask 'b64' must be an ASCII string")
    expected_nbytes = (h * w + 7) // 8
    compressed = base64.b64decode(b64_data.encode("ascii"))
    decompressor = zlib.decompressobj()
    raw = decompressor.decompress(compressed, expected_nbytes + 1)
    if (
        not decompressor.eof
        or decompressor.unconsumed_tail
        or decompressor.unused_data
        or len(raw) != expected_nbytes
    ):
        raise ValueError(
            f"bool mask decompressed length mismatch: expected {expected_nbytes} bytes "
            f"for shape {(h, w)}, got {len(raw)} (eof={decompressor.eof})"
        )
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    return bits[: h * w].reshape((h, w)).astype(bool)


class FastPerceptionFacade(RpcFacade):
    """RPC facade wrapping one shared ``FastRegionFrontend``."""

    def __init__(
        self,
        config: FastPerceptionConfig,
        *,
        frontend: Any | None = None,
    ) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._config = config
        self._frontend = (
            frontend if frontend is not None else FastRegionFrontend(config)
        )
        self._register_rpc()

    def _register_rpc(self) -> None:
        self._rpc["fast_perception.perceive"] = self.perceive
        self._readonly_methods.add("fast_perception.perceive")
        self._rpc["fast_perception.describe"] = self.describe
        self._readonly_methods.add("fast_perception.describe")

    def describe(self) -> dict[str, Any]:
        """Return static backend metadata from the underlying frontend."""
        return dict(self._frontend.describe())

    def perceive(
        self,
        observation_id: str,
        frames: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run batched FastSAM-x + SigLIP2 on encoded RGB + valid_depth frames."""
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError("observation_id must be a nonempty string")
        if not isinstance(frames, list) or not frames:
            raise ValueError("frames must be a nonempty list")

        raw_inputs: list[tuple[np.ndarray, np.ndarray]] = []
        for item in frames:
            rgb = decode_rgb_png(item["rgb_png_b64"])
            valid_depth = decode_bool_mask(
                item["valid_depth"], expected_shape=rgb.shape[:2]
            )
            raw_inputs.append((rgb, valid_depth))

        with self._lock:
            per_frame, stats = self._frontend.perceive_raw(observation_id, raw_inputs)

        encoded_frames: list[list[dict[str, Any]]] = []
        for recognized in per_frame:
            encoded_regions: list[dict[str, Any]] = []
            for region in recognized:
                encoded_regions.append(
                    {
                        "score": float(region["score"]),
                        "valid_mask": encode_bool_mask(region["valid_mask"]),
                        "label": region["label"],
                        "matching": region["matching"],
                        "image_sector": region["image_sector"],
                    }
                )
            encoded_frames.append(encoded_regions)
        return {"frames": encoded_frames, "stats": stats}


def main() -> None:
    """Load FastSAM-x + SigLIP2 and serve perception RPCs until terminated."""
    parser = argparse.ArgumentParser(
        description="Serve FastSAM-x + SigLIP2-base perception over RPC."
    )
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="Watch parent process via stdin pipe and exit when it dies.",
    )
    parser.add_argument(
        "--detector-checkpoint",
        default=None,
        help="Path to FastSAM-x weights (overrides RPENT_FASTSAM_CHECKPOINT).",
    )
    parser.add_argument(
        "--matcher-checkpoint",
        default=None,
        help="Path to SigLIP2 weights (overrides RPENT_SIGLIP2_CHECKPOINT).",
    )
    parser.add_argument(
        "--matcher-backend",
        choices=["siglip2", "siglip2_fast"],
        default="siglip2_fast",
        help="SigLIP2 preprocessing backend (default: siglip2_fast).",
    )
    parser.add_argument(
        "--label-policy",
        choices=["negative_only", "margin"],
        default="negative_only",
        help="Category acceptance policy (default: negative_only).",
    )
    parser.add_argument("--reject-margin", type=float, default=0.02)
    parser.add_argument("--proposal-confidence", type=float, default=0.4)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--max-proposals", type=int, default=100)
    parser.add_argument("--min-mask-pixels", type=int, default=24)
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device string (defaults to cuda:0 if available, else cpu).",
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU device exposed through CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--categories",
        default=",".join(DEFAULT_ALLOWED_CATEGORIES),
        help="Comma-separated category names, including 'unknown'.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s"
    )
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)

    device = args.device
    if device is None:
        torch = require("model-fast_perception", "torch")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    det_ckpt, mat_ckpt = resolve_default_checkpoints(
        args.detector_checkpoint, args.matcher_checkpoint
    )
    categories = tuple(c.strip() for c in args.categories.split(",") if c.strip())
    config = FastPerceptionConfig(
        detector_checkpoint=det_ckpt,
        matcher_checkpoint=mat_ckpt,
        matcher_backend=args.matcher_backend,
        label_policy=args.label_policy,
        reject_margin=args.reject_margin,
        proposal_confidence=args.proposal_confidence,
        image_size=args.image_size,
        max_proposals=args.max_proposals,
        min_mask_pixels=args.min_mask_pixels,
        device=device,
        allowed_categories=categories,
    )
    logger.info("Loading FastSAM (%s) + SigLIP2 (%s) on %s", det_ckpt, mat_ckpt, device)
    facade = FastPerceptionFacade(config)
    logger.info("Fast perception ready in %.2fs", facade._frontend.load_seconds)
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
