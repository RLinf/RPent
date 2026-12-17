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

"""Local FastSAM-x + frozen SigLIP2 region proposal and labeling frontend."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from components.models.fast_perception.matcher import (
    FrozenRegionMatcher,
    validate_vocabulary,
)
from rpent.install import require

DEFAULT_ALLOWED_CATEGORIES: tuple[str, ...] = (
    "table",
    "counter",
    "cabinet",
    "drawer",
    "handle",
    "stove",
    "sink",
    "cup",
    "bowl",
    "plate",
    "bottle",
    "box",
    "unknown",
)


def resolve_default_checkpoints(
    detector_checkpoint: str | None = None,
    matcher_checkpoint: str | None = None,
) -> tuple[str, str]:
    """Resolve FastSAM-x and SigLIP2 checkpoints from explicit arguments or environment variables."""
    det = detector_checkpoint or os.environ.get("RPENT_FASTSAM_CHECKPOINT")
    mat = matcher_checkpoint or os.environ.get("RPENT_SIGLIP2_CHECKPOINT")
    if not det:
        raise ValueError(
            "FastSAM checkpoint is required: pass --detector-checkpoint or set "
            "RPENT_FASTSAM_CHECKPOINT"
        )
    if not mat:
        raise ValueError(
            "SigLIP2 checkpoint is required: pass --matcher-checkpoint or set "
            "RPENT_SIGLIP2_CHECKPOINT"
        )
    return det, mat


@dataclass(frozen=True)
class FastPerceptionConfig:
    """Configuration for the FastSAM-x + frozen SigLIP2 perception frontend."""

    detector_checkpoint: str = ""
    matcher_checkpoint: str = ""
    matcher_backend: str = "siglip2_fast"
    label_policy: str = "negative_only"
    reject_margin: float = 0.02
    proposal_confidence: float = 0.4
    image_size: int = 640
    max_proposals: int = 100
    min_mask_pixels: int = 24
    device: str = "cuda:0"
    allowed_categories: tuple[str, ...] = DEFAULT_ALLOWED_CATEGORIES
    vocabulary_source: str = "operator"


def accepted_label(row: dict[str, Any], policy: str) -> str:
    """Return the accepted category label or ``"unknown"`` under the rejection policy."""
    if policy == "margin":
        return str(row["category"])
    if policy == "negative_only":
        return (
            str(row["closed_set_label"])
            if row["top3"][0]["cosine"] > row["negative_max_cosine"]
            else "unknown"
        )
    raise ValueError(f"unknown fast frontend label policy: {policy!r}")


def image_sector(mask: np.ndarray) -> dict[str, str]:
    """Return a coarse image-frame bearing (left, center, or right) in camera coordinates."""
    rows, cols = np.where(mask)
    if not len(rows):
        raise ValueError("cannot assign a bearing to an empty mask")
    x = float(np.median(cols) / mask.shape[1])
    y = float(np.median(rows) / mask.shape[0])
    return {
        "horizontal": ("left", "center", "right")[min(2, int(x * 3))],
        "vertical": ("upper", "middle", "lower")[min(2, int(y * 3))],
        "reference_frame": "image_pixels_not_world_axes",
        "method": "mask_median_equal_image_thirds",
    }


def _sync_device(torch_mod: Any, device: str) -> None:
    if str(device).startswith("cuda") and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize(device)


class FastRegionFrontend:
    """Share one frozen FastSAM-x + SigLIP2 pair across refreshes; never cache image features."""

    def __init__(self, config: FastPerceptionConfig) -> None:
        if (
            not config.detector_checkpoint
            or not config.matcher_checkpoint
            or not Path(config.detector_checkpoint).is_file()
            or not Path(config.matcher_checkpoint).is_dir()
        ):
            raise ValueError(
                "fast perception checkpoints must already exist locally: "
                f"detector={config.detector_checkpoint!r}, matcher={config.matcher_checkpoint!r}"
            )
        vocab = validate_vocabulary(list(config.allowed_categories))
        assert vocab is not None
        torch = require("model-fast_perception", "torch")
        ultralytics = require("model-fast_perception", "ultralytics")
        FastSAM = ultralytics.FastSAM

        self.config = config
        self._allowed_categories = vocab
        started = time.perf_counter()
        self.detector = FastSAM(config.detector_checkpoint).to(config.device)
        self.matcher = FrozenRegionMatcher(
            config.matcher_checkpoint,
            backend=config.matcher_backend,
            allowed_categories=vocab,
            device=config.device,
            reject_margin=config.reject_margin,
        )
        _sync_device(torch, config.device)
        self.load_seconds = time.perf_counter() - started

    def describe(self) -> dict[str, Any]:
        """Return static frontend metadata and label policy configuration."""
        return {
            "backend": "fastsam_frozen_region_matcher",
            "matcher": self.config.matcher_backend,
            "label_policy": self.config.label_policy,
            "reject_margin": self.config.reject_margin,
            "allowed_categories": list(self._allowed_categories),
            "vocabulary_source": self.config.vocabulary_source,
            "mask_input": "masked_gray",
            "confidence_calibrated": False,
            "action_grounding": "separate_frozen_vlm",
        }

    def perceive_raw(
        self,
        observation_id: str,
        items: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
        """Run batched FastSAM-x + SigLIP2 on ``[(rgb, valid_depth), ...]`` for one observation."""
        torch = require("model-fast_perception", "torch")

        if not items:
            raise ValueError("fast frontend requires at least one camera frame")
        _sync_device(torch, self.config.device)
        started = time.perf_counter()
        predict_kwargs: dict[str, Any] = {
            "imgsz": self.config.image_size,
            "conf": self.config.proposal_confidence,
            "device": self.config.device,
            "retina_masks": True,
            "verbose": False,
            "save": False,
            "iou": 0.9,
            "max_det": self.config.max_proposals,
            "batch": len(items),
        }
        if str(self.config.device).startswith("cuda"):
            predict_kwargs["half"] = True
        results = self.detector.predict(
            [rgb[..., ::-1].copy() for rgb, _ in items],
            **predict_kwargs,
        )
        proposals: list[list[tuple[np.ndarray, float, np.ndarray]]] = []
        for (rgb, valid_depth), result in zip(items, results, strict=True):
            masks = (
                result.masks.data.cpu().numpy().astype(bool)
                if result.masks is not None
                else []
            )
            boxes = result.boxes.data.cpu().numpy() if result.boxes is not None else []
            kept: list[tuple[np.ndarray, float, np.ndarray]] = []
            for mask, box in zip(masks, boxes, strict=True):
                if mask.shape != rgb.shape[:2]:
                    raise ValueError("FastSAM mask differs from calibrated RGB-D shape")
                valid = mask & valid_depth
                if int(valid.sum()) < self.config.min_mask_pixels:
                    continue
                kept.append((mask, float(box[4]), valid))
            proposals.append(kept)
        _sync_device(torch, self.config.device)
        segmented_at = time.perf_counter()

        labels = self.matcher.predict(
            [
                (rgb, [mask for mask, _, _ in kept])
                for (rgb, _), kept in zip(items, proposals, strict=True)
            ],
            style="masked_gray",
        )
        if len(labels) != sum(len(kept) for kept in proposals):
            raise ValueError("fast recognizer must label every proposed region")
        _sync_device(torch, self.config.device)
        labeled_at = time.perf_counter()

        per_frame: list[list[dict[str, Any]]] = []
        offset = 0
        for kept in proposals:
            recognized: list[dict[str, Any]] = []
            for index, (mask, score_det, valid) in enumerate(kept):
                score = labels[offset]
                offset += 1
                category = accepted_label(score, self.config.label_policy)
                recognized.append(
                    {
                        "score": score_det,
                        "mask": mask,
                        "valid_mask": valid,
                        "label": {
                            "region_id": f"r{index}",
                            "category": category,
                            "description": category,
                            "kind": "unknown" if category == "unknown" else "object",
                        },
                        "matching": score,
                        "image_sector": image_sector(mask),
                    }
                )
            per_frame.append(recognized)

        stats = {
            **self.describe(),
            "observation_id": observation_id,
            "segmentation_filter_seconds": segmented_at - started,
            "matching_seconds": labeled_at - segmented_at,
            "frontend_seconds": labeled_at - started,
            "load_seconds": self.load_seconds,
            "timing_scope": "in-process segmentation, valid-depth selection and region labeling only",
        }
        return per_frame, stats

    def perceive(
        self, frames: Any
    ) -> tuple[list[tuple[Any, list[dict[str, Any]]]], dict[str, Any]]:
        """Batch same-observation camera frames carrying ``observation_id``, ``rgb``, and ``world_xyz``."""
        frame_list = list(frames)
        if not frame_list or len({f.observation_id for f in frame_list}) != 1:
            raise ValueError("fast frontend needs same-observation camera frames")
        raw_inputs = [(f.rgb, np.isfinite(f.world_xyz).all(axis=2)) for f in frame_list]
        per_frame, stats = self.perceive_raw(frame_list[0].observation_id, raw_inputs)
        rows = list(zip(frame_list, per_frame, strict=True))
        return rows, stats
