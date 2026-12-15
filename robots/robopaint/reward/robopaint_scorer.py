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

"""Continuous RoboPaint score with spatial, color, and subject evidence."""

import io
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter

from robots.robopaint.contract import CANVAS_SIZE, PAPER_RGB, RoboPaintError
from rpent.utils.logging import get_logger

DINO_MODEL = "facebook/dinov2-base"
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
SIGLIP_MODEL = "google/siglip-so400m-patch14-384"
SIGLIP_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
SCORER_VERSION = "robopaint-v3-provisional"
DINO_SIZE = (392, 280)
DINO_GRID = (20, 28)
SIGLIP_SIZE = (384, 384)
LAB_SIZE = (64, 45)
RAW_COLOR_DELTA = 8
LAB_COLOR_DELTA = 8.0
NON_BLANK_THRESHOLD = 0.01

_LOGGER = get_logger(__name__)
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)


@dataclass(frozen=True)
class ScorerConfig:
    """Parameters compared on independent calibration samples."""

    version: str = SCORER_VERSION
    tau_lab: float = 20.0
    tau_color: float = 14.0
    siglip_bias: float = 0.0
    siglip_preprocessing: Literal["resize", "paper_letterbox", "mean_letterbox"] = (
        "resize"
    )
    subject_gate_floor: float = 0.0
    subject_radius: int = 2
    subject_sigma: float = 1.0

    def __post_init__(self) -> None:
        values = (self.tau_lab, self.tau_color, self.subject_sigma)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(
                "LAB, color, and spatial scales must be finite and positive"
            )
        if (
            not 0.0 <= self.subject_gate_floor <= 1.0
            or not 0.0 <= self.siglip_bias < 1.0
        ):
            raise ValueError("Subject floor and SigLIP bias must be in [0, 1)")
        if type(self.subject_radius) is not int or not 0 <= self.subject_radius <= 6:
            raise ValueError("Subject radius must be an integer in [0, 6]")
        if self.siglip_preprocessing not in {
            "resize",
            "paper_letterbox",
            "mean_letterbox",
        }:
            raise ValueError(
                f"Unknown SigLIP preprocessing: {self.siglip_preprocessing}"
            )


@dataclass(frozen=True)
class ScoreMeasurement:
    """Image evidence reusable across candidate calibration settings."""

    non_blank_ratio: float
    canvas_lab: np.ndarray | None = None
    target_lab: np.ndarray | None = None
    subject: np.ndarray | None = None
    dino: np.ndarray | None = None
    siglip_cosine: float | None = None


def non_blank_ratio(rgb: np.ndarray) -> float:
    """Return the mean count of pixels differing by over eight from native paper."""
    difference = np.abs(rgb.astype(np.int16) - np.asarray(PAPER_RGB, dtype=np.int16))
    return float(np.mean(np.any(difference > RAW_COLOR_DELTA, axis=-1)))


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    srgb = np.asarray(rgb, dtype=np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ _RGB_TO_XYZ.T) / _D65_WHITE
    threshold = 6.0 / 29.0
    curved = np.where(
        xyz > threshold**3, np.cbrt(xyz), xyz / (3 * threshold**2) + 4.0 / 29.0
    )
    x, y, z = np.moveaxis(curved, -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


_PAPER_LAB = _srgb_to_lab(np.asarray(PAPER_RGB))


def low_frequency_lab(image: Image.Image) -> np.ndarray:
    """Return the CIE-LAB representation on the 64×45 paper grid."""
    filtered = image.filter(ImageFilter.GaussianBlur(radius=2))
    return _srgb_to_lab(np.asarray(filtered.resize(LAB_SIZE, Image.Resampling.LANCZOS)))


def lab_foreground(lab: np.ndarray) -> np.ndarray:
    """Return the LAB grid cells that visibly differ from native paper."""
    return np.linalg.norm(lab - _PAPER_LAB, axis=-1) > LAB_COLOR_DELTA


def _decode_png(data: bytes, name: str, *, mask: bool = False) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != CANVAS_SIZE:
                raise ValueError(
                    f"expected {CANVAS_SIZE} PNG, found {image.size} {image.format}"
                )
            if not mask:
                return image.convert("RGB")
            return (
                image.getchannel("A") if "A" in image.getbands() else image.convert("L")
            )
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise RoboPaintError("invalid_png", f"{name}: {exc}", retryable=False) from exc


def _mask_grid(mask: Image.Image) -> np.ndarray:
    return np.asarray(mask.resize(LAB_SIZE, Image.Resampling.BOX)) >= 128


def _soft_subject(
    canvas: np.ndarray,
    reference: np.ndarray,
    subject: np.ndarray,
    candidate: np.ndarray,
    config: ScorerConfig,
) -> tuple[float, float, float]:
    if not np.any(candidate):
        return 0.0, 0.0, 0.0
    width, height = LAB_SIZE
    best_recall = np.zeros(subject.shape, dtype=np.float32)
    best_precision = np.zeros(subject.shape, dtype=np.float32)
    radius = config.subject_radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            ref = (
                slice(max(0, -dy), min(height, height - dy)),
                slice(max(0, -dx), min(width, width - dx)),
            )
            buf = (
                slice(max(0, dy), min(height, height + dy)),
                slice(max(0, dx), min(width, width + dx)),
            )
            distance = np.linalg.norm(canvas[buf] - reference[ref], axis=-1)
            proximity = math.exp(-(dx * dx + dy * dy) / (2 * config.subject_sigma**2))
            match = (
                proximity
                * np.exp(-distance / config.tau_color)
                * subject[ref]
                * candidate[buf]
            )
            np.maximum(best_recall[ref], match, out=best_recall[ref])
            np.maximum(best_precision[buf], match, out=best_precision[buf])
    recall = float(np.mean(best_recall[subject]))
    precision = float(np.mean(best_precision[candidate]))
    total = recall + precision
    return recall, precision, 2 * recall * precision / total if total > 0 else 0.0


def _mean_for_mask(
    values: np.ndarray, mask: np.ndarray, *, empty: float = 0.0
) -> float:
    return float(np.mean(values[mask])) if np.any(mask) else empty


def _dino_mask_mean(scores: np.ndarray, subject_or_change: np.ndarray) -> float:
    height, width = DINO_GRID
    mask_image = Image.fromarray(subject_or_change.astype(np.float32))
    weights = np.asarray(mask_image.resize((width, height), Image.Resampling.BOX))
    return (
        float(np.average(scores, weights=weights))
        if np.any(weights)
        else float(np.mean(scores))
    )


def _prepare_siglip(
    image: Image.Image, mode: str, mean: tuple[float, float, float]
) -> Image.Image:
    if mode == "resize":
        return image
    fitted = image.copy()
    fitted.thumbnail(SIGLIP_SIZE, Image.Resampling.BICUBIC)
    fill = (
        PAPER_RGB if mode == "paper_letterbox" else tuple(round(x * 255) for x in mean)
    )
    result = Image.new("RGB", SIGLIP_SIZE, fill)
    result.paste(
        fitted,
        tuple(
            (target - size) // 2
            for target, size in zip(SIGLIP_SIZE, fitted.size, strict=True)
        ),
    )
    return result


class RoboPaintScorer:
    """Load pinned DINOv2 and SigLIP encoders on the dedicated reward device."""

    def __init__(
        self,
        device: str = "cuda",
        *,
        dino_model: str = DINO_MODEL,
        siglip_model: str = SIGLIP_MODEL,
        local_files_only: bool = False,
        config: ScorerConfig | None = None,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, Dinov2Model, SiglipVisionModel

        self.config = config or ScorerConfig()
        self.scorer_version = self.config.version
        self._torch = torch
        self._device = torch.device(device)
        self._dtype = torch.float16 if self._device.type == "cuda" else torch.float32

        def model_options(source: str, repo: str, revision: str) -> dict[str, Any]:
            options: dict[str, Any] = {"local_files_only": local_files_only}
            if source == repo:
                options["revision"] = revision
            return options

        dino_options = model_options(dino_model, DINO_MODEL, DINO_REVISION)
        siglip_options = model_options(siglip_model, SIGLIP_MODEL, SIGLIP_REVISION)
        self._dino_processor = AutoImageProcessor.from_pretrained(
            dino_model, use_fast=False, **dino_options
        )
        self._siglip_processor = AutoImageProcessor.from_pretrained(
            siglip_model, use_fast=False, **siglip_options
        )
        self._dino = Dinov2Model.from_pretrained(dino_model, **dino_options)
        self._dino = self._dino.to(device=self._device, dtype=self._dtype).eval()
        self._siglip = SiglipVisionModel.from_pretrained(siglip_model, **siglip_options)
        self._siglip = self._siglip.to(device=self._device, dtype=self._dtype).eval()

    def _image_similarity(self, pair: list[Image.Image]) -> tuple[np.ndarray, float]:
        torch = self._torch
        dino_images = [
            image.resize(DINO_SIZE, Image.Resampling.BICUBIC) for image in pair
        ]
        dino_inputs = self._dino_processor(
            images=dino_images,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        ).pixel_values
        height, width = DINO_GRID
        expected_shape = (len(pair), 3, DINO_SIZE[1], DINO_SIZE[0])
        if tuple(dino_inputs.shape) != expected_shape:
            raise RuntimeError(
                f"DINOv2 processor expected {expected_shape}, found {tuple(dino_inputs.shape)}"
            )
        preparation = self.config.siglip_preprocessing
        image_mean = tuple(self._siglip_processor.image_mean)
        siglip_images = [
            _prepare_siglip(image, preparation, image_mean) for image in pair
        ]
        siglip_inputs = self._siglip_processor(
            images=siglip_images, return_tensors="pt", do_resize=preparation == "resize"
        ).pixel_values
        expected_siglip = (len(pair), 3, SIGLIP_SIZE[1], SIGLIP_SIZE[0])
        if tuple(siglip_inputs.shape) != expected_siglip:
            raise RuntimeError(
                f"SigLIP processor expected {expected_siglip}, found {tuple(siglip_inputs.shape)}"
            )
        with torch.inference_mode():
            dino_inputs = dino_inputs.to(device=self._device, dtype=self._dtype)
            tokens = self._dino(pixel_values=dino_inputs).last_hidden_state
            if tokens.ndim != 3 or tuple(tokens.shape[:2]) != (
                len(pair),
                height * width + 1,
            ):
                raise RuntimeError(
                    f"DINOv2 expected {height * width + 1} tokens, found {tuple(tokens.shape)}"
                )
            patches = tokens[:, 1:, :].reshape(
                len(pair), height, width, tokens.shape[-1]
            )
            patches = torch.nn.functional.normalize(patches.float(), dim=-1)
            dino = (patches[0] * patches[1]).sum(dim=-1).clamp(0.0, 1.0)
            siglip_inputs = siglip_inputs.to(device=self._device, dtype=self._dtype)
            vectors = self._siglip(pixel_values=siglip_inputs).pooler_output
            vectors = torch.nn.functional.normalize(vectors.float(), dim=-1)
            similarity = torch.dot(vectors[0], vectors[1]).item()
        return dino.cpu().numpy(), float(similarity)

    def score(
        self,
        canvas: bytes,
        reference: bytes,
        subject_mask: bytes | None = None,
        *,
        stage: int | None = None,
    ) -> dict[str, Any]:
        """Return a finite reward and its component scores."""
        return score_measurement(
            self.measure(canvas, reference, subject_mask, stage=stage), self.config
        )

    def measure(
        self,
        canvas: bytes,
        reference: bytes,
        subject_mask: bytes | None = None,
        *,
        stage: int | None = None,
    ) -> ScoreMeasurement:
        """Extract image evidence with the configured SigLIP input geometry."""
        if stage is not None and (type(stage) is not int or stage not in {1, 2, 3}):
            raise RoboPaintError(
                "invalid_stage",
                f"Expected stage 1, 2, 3, or omitted, found {stage}",
                retryable=False,
            )
        if stage == 2 and subject_mask is None:
            raise RoboPaintError(
                "subject_mask_required",
                "Stage 2 requires a subject mask",
                retryable=False,
            )
        if stage in {1, 3} and subject_mask is not None:
            raise RoboPaintError(
                "invalid_subject_mask",
                f"Stage {stage} does not use an explicit subject mask",
                retryable=False,
            )
        image = _decode_png(canvas, "canvas")
        target = _decode_png(reference, "reference")
        mask_image = (
            _decode_png(subject_mask, "subject_mask", mask=True)
            if subject_mask is not None
            else None
        )
        marked = non_blank_ratio(np.asarray(image))
        if marked < NON_BLANK_THRESHOLD:
            return ScoreMeasurement(marked)
        canvas_lab = low_frequency_lab(image)
        target_lab = low_frequency_lab(target)
        subject = None
        if mask_image is not None:
            subject = _mask_grid(mask_image)
        elif stage == 1:
            subject = lab_foreground(target_lab)
        if subject is not None and not np.any(subject):
            _LOGGER.warning("RoboPaint scoring subject mask is empty on the LAB grid")
            subject = None
        dino, siglip_cosine = self._image_similarity([image, target])
        return ScoreMeasurement(
            marked, canvas_lab, target_lab, subject, dino, siglip_cosine
        )


def score_measurement(
    measurement: ScoreMeasurement, config: ScorerConfig
) -> dict[str, Any]:
    """Apply one score configuration to a previously measured image pair."""
    marked = measurement.non_blank_ratio
    white_gate = marked < NON_BLANK_THRESHOLD
    components: dict[str, float] = {
        "non_blank_ratio": marked,
        "white_paper_gate": float(white_gate),
        "lab_global": 0.0,
        "dino_global": 0.0,
        "siglip": 0.0,
        "subject_gate": 0.0,
    }
    if white_gate:
        return {
            "reward": 0.0,
            "reward_components": components,
            "scorer_version": config.version,
        }

    canvas_lab, target_lab = measurement.canvas_lab, measurement.target_lab
    dino, similarity = measurement.dino, measurement.siglip_cosine
    assert (
        canvas_lab is not None
        and target_lab is not None
        and dino is not None
        and similarity is not None
    )
    distance = np.linalg.norm(canvas_lab - target_lab, axis=-1)
    lab = np.exp(-distance / config.tau_lab)
    bias = config.siglip_bias
    siglip = float(np.clip((similarity - bias) / (1 - bias), 0.0, 1.0))
    lab_global, dino_global = float(np.mean(lab)), float(np.mean(dino))
    reward = 0.35 * lab_global + 0.35 * dino_global + 0.30 * siglip
    components.update(
        lab_global=lab_global, dino_global=dino_global, siglip=siglip, subject_gate=1.0
    )
    subject = measurement.subject
    if subject is not None:
        foreground = lab_foreground(canvas_lab)
        candidate = foreground & (subject | (distance > LAB_COLOR_DELTA))
        recall, precision, soft_f1 = _soft_subject(
            canvas_lab, target_lab, subject, candidate, config
        )
        floor = config.subject_gate_floor
        gate = floor + (1 - floor) * soft_f1
        lab_subject = _mean_for_mask(lab, subject)
        dino_subject = _dino_mask_mean(dino, subject | candidate)
        lab_background = _mean_for_mask(lab, ~subject, empty=lab_global)
        reward = gate * (
            0.38 * lab_subject
            + 0.35 * dino_subject
            + 0.17 * siglip
            + 0.10 * lab_background
        )
        components.update(
            subject_gate=gate,
            subject_recall=recall,
            subject_precision=precision,
            subject_soft_f1=soft_f1,
            subject_ratio=float(np.mean(subject)),
            lab_subject=lab_subject,
            dino_subject=dino_subject,
            lab_background=lab_background,
        )
    if not math.isfinite(reward):
        raise RoboPaintError(
            "invalid_reward",
            "RoboPaint embeddings produced a non-finite score",
            retryable=False,
        )
    return {
        "reward": float(np.clip(reward, 0.0, 1.0)),
        "reward_components": components,
        "scorer_version": config.version,
    }
