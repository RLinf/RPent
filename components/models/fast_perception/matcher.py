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

"""Frozen SigLIP2 region/text matcher for closed-set region categorization.

Similarity ranks are not calibrated confidence scores, instance IDs, or grasp points.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from rpent.install import require

NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a photo of a robot arm.",
    "a photo of a robot gripper.",
    "a photo of an empty background.",
)


def validate_vocabulary(
    allowed_categories: list[str] | tuple[str, ...] | None,
    *,
    max_categories: int = 32,
) -> list[str] | None:
    """Validate a closed-set category list that includes ``unknown``."""
    if allowed_categories is None:
        return None
    items = (
        list(allowed_categories)
        if isinstance(allowed_categories, tuple)
        else allowed_categories
    )
    if (
        not isinstance(items, list)
        or not 1 <= len(items) <= max_categories
        or any(
            not isinstance(s, str)
            or not 1 <= len(s) <= 80
            or s != s.strip()
            or any(ord(c) < 32 for c in s)
            for s in items
        )
        or len(set(items)) != len(items)
        or "unknown" not in items
    ):
        raise ValueError(
            f"allowed_categories requires 1-{max_categories} unique short labels including unknown"
        )
    return list(items)


def region_crops(
    rgb: np.ndarray,
    masks: list[np.ndarray],
    *,
    style: str,
    padding: int = 8,
) -> list[Image.Image]:
    """Crop each binary mask from ``rgb`` with ``padding`` pixels; ``masked_gray`` fills outside with 127."""
    if style not in {"bbox", "masked_gray"} or padding < 0:
        raise ValueError("invalid region crop configuration")
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB must be HxWx3 uint8")
    crops: list[Image.Image] = []
    for mask in masks:
        if mask.dtype != bool or mask.shape != rgb.shape[:2] or not mask.any():
            raise ValueError("nonempty boolean mask must align with RGB")
        y, x = np.where(mask)
        left, top = max(0, int(x.min()) - padding), max(0, int(y.min()) - padding)
        right = min(rgb.shape[1], int(x.max()) + padding + 1)
        bottom = min(rgb.shape[0], int(y.max()) + padding + 1)
        crop = rgb[top:bottom, left:right].copy()
        if style == "masked_gray":
            crop[~mask[top:bottom, left:right]] = 127
        crops.append(Image.fromarray(crop))
    return crops


def rank_regions(
    scores: np.ndarray,
    labels: list[str],
    *,
    reject_margin: float = 0.02,
) -> list[dict[str, Any]]:
    """Report raw positive top-1 as well as an explicitly heuristic rejection gate.

    Columns after ``labels`` are generic robot/gripper/background distractors.
    Their victory maps to ``unknown``.
    """
    if not labels or len(labels) != len(set(labels)) or "unknown" in labels:
        raise ValueError("labels must be unique non-unknown categories")
    if (
        scores.ndim != 2
        or scores.shape[1] < len(labels)
        or not np.isfinite(scores).all()
        or reject_margin < 0
    ):
        raise ValueError("invalid score matrix or reject margin")
    result: list[dict[str, Any]] = []
    for row in scores:
        order = np.argsort(-row[: len(labels)], kind="stable")
        best = int(order[0])
        second = float(row[order[1]]) if len(order) > 1 else -1.0
        negative = float(row[len(labels) :].max()) if len(row) > len(labels) else -1.0
        margin = float(row[best]) - max(second, negative)
        rejected = negative >= float(row[best]) or margin < reject_margin
        result.append(
            {
                "closed_set_label": labels[best],
                "category": "unknown" if rejected else labels[best],
                "cosine_margin": margin,
                "negative_max_cosine": negative,
                "top3": [
                    {"label": labels[int(i)], "cosine": float(row[int(i)])}
                    for i in order[:3]
                ],
                "rejection_rule": "generic_negative_or_uncalibrated_cosine_margin",
            }
        )
    return result


def _unwrap_features(output: Any) -> Any:
    return output.pooler_output if hasattr(output, "pooler_output") else output


class FrozenRegionMatcher:
    """Encode region batches with SigLIP2; cache normalized text embeddings once per instance."""

    def __init__(
        self,
        checkpoint: str,
        *,
        backend: str = "siglip2_fast",
        allowed_categories: list[str] | tuple[str, ...],
        device: str = "cuda:0",
        reject_margin: float = 0.02,
        max_categories: int = 32,
        label_descriptions: dict[str, str] | None = None,
    ) -> None:
        torch = require("model-fast_perception", "torch")
        transformers = require("model-fast_perception", "transformers")
        AutoModel = transformers.AutoModel
        AutoProcessor = transformers.AutoProcessor

        vocabulary = validate_vocabulary(
            allowed_categories, max_categories=max_categories
        )
        if vocabulary is None or vocabulary == ["unknown"]:
            raise ValueError("matcher requires at least one positive category")
        if backend not in {"siglip2", "siglip2_fast"}:
            raise ValueError(f"unsupported matcher backend: {backend!r}")
        self.backend = backend
        self.device = device
        use_fp16 = str(device).startswith("cuda")
        self._dtype = torch.float16 if use_fp16 else torch.float32
        self.inference_precision = "fp16" if use_fp16 else "fp32"
        self.labels = [c for c in vocabulary if c != "unknown"]
        self.reject_margin = float(reject_margin)
        if label_descriptions is not None and set(label_descriptions) != set(
            self.labels
        ):
            raise ValueError("label descriptions must cover exactly the closed labels")
        self.prompts = [
            f"a photo of a {label_descriptions[label] if label_descriptions is not None else label}."
            for label in self.labels
        ] + list(NEGATIVE_PROMPTS)

        self.processor = AutoProcessor.from_pretrained(
            checkpoint, local_files_only=True, use_fast=(backend == "siglip2_fast")
        )
        self.model = (
            AutoModel.from_pretrained(
                checkpoint, local_files_only=True, dtype=self._dtype
            )
            .eval()
            .to(device)
        )
        text = self.processor(
            text=self.prompts,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            features = _unwrap_features(self.model.get_text_features(**text))
        self.text_features = torch.nn.functional.normalize(features.float(), dim=-1)

    def predict(
        self,
        frames: list[tuple[np.ndarray, list[np.ndarray]]],
        *,
        style: str = "masked_gray",
        return_features: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], np.ndarray]:
        """Crop masks, preprocess, run SigLIP2 vision encoder, and rank against cached text embeddings."""
        torch = require("model-fast_perception", "torch")

        crops = [
            crop
            for rgb, masks in frames
            for crop in region_crops(rgb, masks, style=style)
        ]
        if not crops:
            empty_feats = np.empty((0, self.text_features.shape[-1]), np.float32)
            return ([], empty_feats) if return_features else []

        with torch.inference_mode():
            proc_kwargs: dict[str, Any] = {"images": crops, "return_tensors": "pt"}
            if self.backend == "siglip2_fast":
                proc_kwargs["device"] = self.device
            pixels = self.processor.image_processor(**proc_kwargs)["pixel_values"].to(
                self.device, dtype=self._dtype
            )
            features = _unwrap_features(
                self.model.get_image_features(pixel_values=pixels)
            )
            normalized = torch.nn.functional.normalize(features.float(), dim=-1)
            scores = normalized @ self.text_features.T
            rows = rank_regions(
                scores.cpu().numpy(), self.labels, reject_margin=self.reject_margin
            )
            return (rows, normalized.cpu().numpy()) if return_features else rows
