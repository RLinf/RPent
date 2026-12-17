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

"""Local Role-RPC server owning the SAM 3.0 image segmentation model.

Run manually with::

    SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
        python -m components.models.sam3.server \
        --transport http --host 127.0.0.1 --port 8114

RPent starts this subprocess automatically when ``SAM3_CHECKPOINT_PATH`` is
exported and no external ``--segmenter-url`` / ``--segmenter-sam3-url`` /
``--sam3-endpoint`` overrides it. The service
exposes ``segmenter.describe`` and ``segmenter.segment`` using unified
``point_xy = [x, y]`` (``[col, row]``) and ``box_xyxy = [x1, y1, x2, y2]``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import logging
import math
import os
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from components.infra.inference.clients import SegmenterClient
from components.infra.inference.server import RoleRpcServer
from rpent.install import require
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.logging import get_logger

logger = get_logger("sam3_server")


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return value.detach().float().cpu().numpy()


def _decode_image_rgb(image: Any) -> np.ndarray:
    """Decode encoded image bytes, base64, or HxWx3 RGB array into uint8 RGB."""
    if isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] not in {3, 4}:
            raise ValueError(
                f"expected HxWx3 or HxWx4 RGB array, got shape {arr.shape}"
            )
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return np.ascontiguousarray(arr, dtype=np.uint8)

    if isinstance(image, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(image)
    elif isinstance(image, str):
        raw_bytes = base64.b64decode(image, validate=True)
    else:
        raise ValueError(
            f"image must be numpy.ndarray or encoded bytes, got {type(image).__name__}"
        )
    if not raw_bytes:
        raise ValueError("image payload is empty")

    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw_bytes)) as source:
            rgb = source.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    except Exception as exc:
        raise ValueError(f"invalid image data: {exc}") from exc


def _mask_to_box_xyxy(mask: np.ndarray) -> list[float] | None:
    rows, cols = np.where(mask)
    if not len(rows):
        return None
    return [
        float(cols.min()),
        float(rows.min()),
        float(cols.max() + 1),
        float(rows.max() + 1),
    ]


class Sam3Service:
    """Thread-safe local SAM 3.0 segmentation service for Role-RPC."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        load: bool = True,
        segment_fn: Callable[
            [np.ndarray, str | None, list[float] | None, list[float] | None, float],
            dict[str, Any],
        ]
        | None = None,
    ) -> None:
        self._checkpoint = str(checkpoint) if checkpoint is not None else None
        self._checkpoint_path: str | None = self._checkpoint
        self._segment_fn = segment_fn
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._device = "cuda" if segment_fn is None else "custom"
        self._lock = threading.Lock()
        self._image_digest: str | None = None
        self._image_state: dict[str, Any] | None = None
        self._loaded = segment_fn is not None
        if load and segment_fn is None:
            self._load(checkpoint)

    def _load(self, checkpoint: str | Path | None) -> None:
        """Lazily import SAM 3.0 dependencies and load checkpoint onto GPU."""
        raw_checkpoint = checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
        if not raw_checkpoint:
            raise RuntimeError(
                "SAM3_CHECKPOINT_PATH is not set; export the path to sam3.pt "
                "or pass --checkpoint before starting RPent"
            )

        torch = require("model-sam3", "torch")
        Sam3Processor = require(
            "model-sam3", "sam3.model.sam3_image_processor"
        ).Sam3Processor
        build_sam3_image_model = require(
            "model-sam3", "sam3.model_builder"
        ).build_sam3_image_model

        if not torch.cuda.is_available():
            raise RuntimeError("local SAM3 requires a CUDA-capable GPU")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(0)

        resolved = Path(raw_checkpoint).expanduser().resolve()
        if resolved.is_dir() and (resolved / "sam3.pt").is_file():
            resolved = resolved / "sam3.pt"
        if not resolved.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {resolved}")
        checkpoint_path = str(resolved)

        logger.info("loading SAM 3.0 checkpoint: %s", checkpoint_path)
        try:
            model = build_sam3_image_model(
                device="cuda",
                checkpoint_path=checkpoint_path,
                load_from_HF=False,
                enable_inst_interactivity=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"failed to load SAM 3.0 checkpoint: {checkpoint_path}"
            ) from exc

        self._torch = torch
        self._model = model
        self._processor = Sam3Processor(model, device="cuda", confidence_threshold=0.0)
        self._checkpoint_path = checkpoint_path
        self._device = "cuda"
        self._loaded = True

    def _inference_context(self) -> Any:
        if self._torch is None or not self._device.startswith("cuda"):
            return nullcontext()
        return self._torch.autocast("cuda", dtype=self._torch.bfloat16)

    def _state_for_rgb(self, rgb: np.ndarray) -> dict[str, Any]:
        from PIL import Image

        digest = hashlib.sha256(
            f"{rgb.shape[0]}x{rgb.shape[1]}:".encode("ascii") + rgb.tobytes()
        ).hexdigest()
        if digest == self._image_digest and self._image_state is not None:
            return self._image_state
        pil_img = Image.fromarray(rgb, mode="RGB")
        with self._inference_context():
            state = self._processor.set_image(pil_img)
        self._image_digest = digest
        self._image_state = state
        return state

    @staticmethod
    def _select_top(
        *,
        masks: Any,
        scores: Any,
        boxes: Any,
        min_score: float,
    ) -> dict[str, Any]:
        if masks is None or scores is None:
            return {
                "found": False,
                "score": None,
                "box_xyxy": None,
                "mask": None,
                "mask_shape": None,
                "reason": "SAM3 returned no candidate",
            }
        masks_array = _to_numpy(masks)
        scores_array = _to_numpy(scores).reshape(-1)
        if masks_array.size == 0 or scores_array.size == 0:
            return {
                "found": False,
                "score": None,
                "box_xyxy": None,
                "mask": None,
                "mask_shape": None,
                "reason": "SAM3 returned no candidate",
            }
        if masks_array.ndim == 4 and masks_array.shape[1] == 1:
            masks_array = masks_array[:, 0]
        if masks_array.ndim == 2:
            masks_array = masks_array[None]
        if masks_array.ndim != 3 or masks_array.shape[0] != scores_array.shape[0]:
            raise RuntimeError(
                "unexpected SAM3 candidate shapes: "
                f"masks={masks_array.shape}, scores={scores_array.shape}"
            )

        index = int(np.argmax(scores_array))
        score = float(scores_array[index])
        box_xyxy: list[float] | None = None
        if boxes is not None:
            boxes_array = _to_numpy(boxes)
            if boxes_array.ndim >= 2 and index < boxes_array.shape[0]:
                box_xyxy = [float(v) for v in boxes_array[index].reshape(-1)[:4]]
        if score < min_score:
            return {
                "found": False,
                "score": score,
                "box_xyxy": box_xyxy,
                "mask": None,
                "mask_shape": None,
                "reason": f"top score {score:.3f} is below min_score {min_score:.3f}",
            }

        mask = np.ascontiguousarray(masks_array[index] > 0, dtype=bool)
        if mask.ndim != 2 or not mask.any():
            return {
                "found": False,
                "score": score,
                "box_xyxy": box_xyxy,
                "mask": None,
                "mask_shape": None,
                "reason": "SAM3 returned an empty mask",
            }
        if box_xyxy is None:
            box_xyxy = _mask_to_box_xyxy(mask)
        return {
            "found": True,
            "score": score,
            "box_xyxy": box_xyxy,
            "mask": mask,
            "mask_shape": [int(mask.shape[0]), int(mask.shape[1])],
            "reason": None,
        }

    def describe(self) -> dict[str, Any]:
        """Return ``segmenter.describe`` capability metadata for local SAM 3.0."""
        return {
            "role": "segmenter",
            "variant": "sam3",
            "model": "sam3",
            "checkpoint": self._checkpoint_path,
            "device": self._device,
            "capabilities": ["segment"],
            "coordinate_convention": "xy_col_row",
        }

    def segment(
        self,
        image: Any = None,
        *,
        text_prompt: str | None = None,
        point_xy: Sequence[float | int] | None = None,
        box_xyxy: Sequence[float | int] | None = None,
        min_score: float = 0.2,
        frame_ref: str | None = None,
    ) -> dict[str, Any]:
        """Segment ``image`` via ``text_prompt``, ``point_xy = [x, y]``, or ``box_xyxy``."""
        if image is None:
            if frame_ref is not None:
                raise ValueError(
                    "local SAM3 server requires inline 'image'; 'frame_ref' is not supported"
                )
            raise ValueError("segment requires 'image'")

        cleaned_prompt = (
            text_prompt.strip()
            if isinstance(text_prompt, str) and text_prompt.strip()
            else None
        )
        has_text = cleaned_prompt is not None
        has_point = point_xy is not None
        has_box = box_xyxy is not None
        if not has_text and not has_point and not has_box:
            raise ValueError(
                "provide at least one of text_prompt, point_xy, or box_xyxy"
            )
        if has_text and (has_point or has_box):
            raise ValueError("text_prompt cannot be combined with point_xy or box_xyxy")

        try:
            score_thresh = float(min_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"min_score must be a number, got {min_score!r}") from exc
        if not math.isfinite(score_thresh) or not 0.0 <= score_thresh <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        rgb = _decode_image_rgb(image)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])

        norm_point: list[float] | None = None
        if has_point:
            assert point_xy is not None
            if not isinstance(point_xy, (list, tuple)) or len(point_xy) != 2:
                raise ValueError("point_xy must be [x, y]")
            x_val, y_val = float(point_xy[0]), float(point_xy[1])
            if not math.isfinite(x_val) or not math.isfinite(y_val):
                raise ValueError(f"point_xy must be finite, got {point_xy!r}")
            if not (0.0 <= x_val < width and 0.0 <= y_val < height):
                raise ValueError(
                    f"point_xy {[x_val, y_val]} is outside image bounds "
                    f"[{width}, {height}]"
                )
            norm_point = [x_val, y_val]

        norm_box: list[float] | None = None
        if has_box:
            assert box_xyxy is not None
            if not isinstance(box_xyxy, (list, tuple)) or len(box_xyxy) != 4:
                raise ValueError("box_xyxy must be [x1, y1, x2, y2]")
            x1, y1, x2, y2 = (float(v) for v in box_xyxy)
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                raise ValueError(f"box_xyxy must be finite, got {box_xyxy!r}")
            if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
                raise ValueError(
                    f"box_xyxy {[x1, y1, x2, y2]} is invalid for image bounds "
                    f"[{width}, {height}]"
                )
            norm_box = [x1, y1, x2, y2]

        if self._segment_fn is not None:
            with self._lock:
                raw = dict(
                    self._segment_fn(
                        rgb, cleaned_prompt, norm_point, norm_box, score_thresh
                    )
                )
            mask = raw.get("mask")
            if mask is not None:
                mask = np.ascontiguousarray(mask, dtype=bool)
                raw["mask"] = mask
                raw.setdefault("mask_shape", [int(mask.shape[0]), int(mask.shape[1])])
                if raw.get("box_xyxy") is None:
                    raw["box_xyxy"] = _mask_to_box_xyxy(mask)
            return raw

        if not self._loaded:
            self._load(self._checkpoint)
        with self._lock:
            state = self._state_for_rgb(rgb)
            if cleaned_prompt is not None:
                with self._inference_context():
                    output = self._processor.set_text_prompt(
                        prompt=cleaned_prompt, state=state
                    )
                return self._select_top(
                    masks=output.get("masks"),
                    scores=output.get("scores"),
                    boxes=output.get("boxes"),
                    min_score=score_thresh,
                )

            if getattr(self._model, "inst_interactive_predictor", None) is None:
                raise RuntimeError("SAM3 instance interactivity is not enabled")
            predict_kwargs: dict[str, Any] = {"multimask_output": True}
            if norm_point is not None:
                # SAM3 predict_inst takes point_coords in [x, y] ([col, row]) pixel order.
                predict_kwargs["point_coords"] = np.asarray(
                    [[norm_point[0], norm_point[1]]], dtype=np.float32
                )
                predict_kwargs["point_labels"] = np.asarray([1], dtype=np.int64)
            if norm_box is not None:
                predict_kwargs["box"] = np.asarray([norm_box], dtype=np.float32)
            with self._inference_context():
                masks, scores, _ = self._model.predict_inst(state, **predict_kwargs)
            return self._select_top(
                masks=masks,
                scores=scores,
                boxes=None,
                min_score=score_thresh,
            )


def create_server(
    service: Sam3Service,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    enable_shm_responses: bool = True,
) -> RoleRpcServer:
    """Wrap ``service`` in a :class:`RoleRpcServer` exposing ``segmenter.*``."""
    server = RoleRpcServer(
        role="segmenter.sam3",
        host=host,
        port=port,
        enable_shm_responses=enable_shm_responses,
        health_callback=lambda: {"variant": "sam3", "model": "sam3"},
    )
    server.register("segmenter.describe", service.describe, readonly=True)
    server.register("segmenter.segment", service.segment, readonly=False)
    return server


def add_sam3_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register shared ``--sam3-endpoint`` and ``--sam3-cuda-device`` CLI options."""
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help="HTTP/Unix URL of an existing SAM3 Role-RPC server. "
        "If unset alongside --segmenter-url/--segmenter-sam3-url "
        "and SAM3_CHECKPOINT_PATH is set, a local SAM3 server is spawned.",
    )
    parser.add_argument(
        "--sam3-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local SAM3 service; may share GPUs with other "
        "services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )


def spawn_sam3_server(
    output_dir: Path,
    *,
    cuda_device: str | int | None = None,
    checkpoint: str | None = None,
    host: str = "127.0.0.1",
    port: int | None = None,
    timeout_s: float = 120.0,
) -> tuple[ProcessDaemon, SegmenterClient]:
    """Spawn a local ``components.models.sam3.server`` subprocess and return client."""
    resolved_checkpoint = checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
    if not resolved_checkpoint:
        raise RuntimeError(
            "SAM3_CHECKPOINT_PATH is not set; export the path to sam3.pt "
            "or pass --checkpoint before starting local SAM3"
        )
    bound_port = pick_free_port(host) if port is None else int(port)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "components.models.sam3.server",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(bound_port),
        "--parent-watch",
        "--checkpoint",
        str(resolved_checkpoint),
    ]
    env_overrides: dict[str, str] = {"SAM3_CHECKPOINT_PATH": str(resolved_checkpoint)}
    if cuda_device is not None:
        cmd.extend(["--cuda-device", str(cuda_device)])
        env_overrides["CUDA_VISIBLE_DEVICES"] = str(cuda_device)

    daemon = ProcessDaemon(
        name="sam3_server",
        cmd=cmd,
        env_overrides=env_overrides,
        log_path=str(Path(output_dir) / "sam3_server.log"),
    )
    daemon.start()
    try:
        client = SegmenterClient(f"http://{host}:{bound_port}", timeout_s=timeout_s)
        if hasattr(daemon, "add_cleanup"):
            daemon.add_cleanup(client.close)
    except BaseException:
        daemon.stop()
        raise
    return daemon, client


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RPent local SAM 3.0 Role-RPC server")
    parser.add_argument("--transport", choices=["http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8114)
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU device exposed through CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to sam3.pt checkpoint (defaults to SAM3_CHECKPOINT_PATH).",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="Watch parent process via stdin pipe and exit when it dies.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Load SAM3 and serve Role-RPC requests until terminated."""
    args = _build_argparser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.cuda_device is not None:
        target = str(args.cuda_device)
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None and prev != target:
            logging.warning(
                "CUDA_VISIBLE_DEVICES=%s is already set; overriding with --cuda-device=%s",
                prev,
                args.cuda_device,
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = target
    checkpoint = args.checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
    service = Sam3Service(checkpoint)
    server = create_server(service, host=args.host, port=args.port)
    server.serve(parent_watch=args.parent_watch)


__all__ = [
    "Sam3Service",
    "add_sam3_cli_args",
    "create_server",
    "main",
    "spawn_sam3_server",
]


if __name__ == "__main__":
    main()
