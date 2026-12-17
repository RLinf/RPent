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
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from components.models.robopaint.config import SCORER_CONFIG, ScorerConfig
from components.models.robopaint.contract import CANVAS_SIZE, PAPER_RGB, RoboPaintError
from rpent.utils.logging import get_logger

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
class ScoreMeasurement:
    """Pixel, patch and global features for the submitted and reference images."""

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


def _dino_mask_mean(scores: np.ndarray, subject_or_change: np.ndarray) -> float:
    height, width = DINO_GRID
    mask_image = Image.fromarray(subject_or_change.astype(np.float32))
    weights = np.asarray(mask_image.resize((width, height), Image.Resampling.BOX))
    return (
        float(np.average(scores, weights=weights))
        if np.any(weights)
        else float(np.mean(scores))
    )


def _subject_background(
    reference: np.ndarray, support: np.ndarray | None
) -> np.ndarray:
    """Interpolate background LAB from the two sides of the annotated silhouette."""
    if support is None:
        return _PAPER_LAB
    # Expand the support to exclude the low-pass filter's edge from the samples.
    expanded = (
        np.asarray(
            Image.fromarray(support).convert("L").filter(ImageFilter.MaxFilter(5))
        )
        > 0
    )
    background = reference.copy()
    x = np.arange(reference.shape[1])
    for y, row in enumerate(expanded):
        outside = ~row
        if outside.any():
            for channel in range(3):
                background[y, row, channel] = np.interp(
                    x[row], x[outside], reference[y, outside, channel]
                )
        else:
            background[y] = _PAPER_LAB
    return background


def _ink_mass(lab: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Continuous equivalent marked area, suppressing subtle substrate differences."""
    squared = np.sum(np.square(lab - background), axis=-1, dtype=np.float64)
    return squared / (squared + LAB_COLOR_DELTA**2)


# Native paper and measured dry swatch RGB values from the sealed palette.
PALETTE_RGB = np.asarray(
    [
        [251, 250, 243],
        [1, 1, 1],
        [128, 31, 184],
        [243, 10, 12],
        [47, 59, 65],
        [248, 246, 230],
        [240, 149, 62],
        [225, 52, 22],
        [62, 98, 62],
        [26, 95, 141],
        [123, 189, 220],
    ],
    dtype=np.float32,
)
PALETTE_LAB = _srgb_to_lab(PALETTE_RGB)


def structure_component(m: ScoreMeasurement) -> float:
    """Score the layout near reference edges with tolerance for reachable swatches."""
    r, c = m.target_lab, m.canvas_lab
    # Delta-E to reachable reference swatches. Also preserve exact original colors.
    d = np.linalg.norm(r[:, :, None, :] - PALETTE_LAB, axis=-1)
    best = d.min(axis=-1)
    # Near-tied swatches can both be plausible color approximations.
    allowed = d <= best[:, :, None] + 6.0
    cd = np.linalg.norm(c[:, :, None, :] - PALETTE_LAB, axis=-1)
    cost = np.minimum(
        np.linalg.norm(c - r, axis=-1), np.where(allowed, cd, np.inf).min(axis=-1)
    )
    # Large-scale boundaries are tolerant to brush placement at one grid cell.
    gy, gx = np.gradient(r, axis=(0, 1))
    edge = np.linalg.norm(gy, axis=-1) + np.linalg.norm(gx, axis=-1)
    weights = 0.2 + edge / (edge.mean() + 1e-6)
    color = float(np.average(np.exp(-cost / 18.0), weights=weights))
    patch = _dino_mask_mean(m.dino, edge > edge.mean())
    # Compare neighboring color differences over a brush-scale baseline.
    # Error for a flat candidate spanning a target boundary is large in either direction.
    edge_match = []
    edge_weight = []
    for axis in (0, 1):
        v = np.swapaxes(r, 0, axis)
        u = np.swapaxes(c, 0, axis)
        vr = v[4:] - v[:-4]
        ur = u[4:] - u[:-4]
        dist = np.linalg.norm(vr, axis=-1)
        actual = np.linalg.norm(ur, axis=-1)
        match = np.minimum(actual + 8.0, dist + 8.0) / np.maximum(
            actual + 8.0, dist + 8.0
        )
        edge_match.append(float((dist * match).sum()))
        edge_weight.append(float(dist.sum()))
    shape = sum(edge_match) / sum(edge_weight) if sum(edge_weight) > 0 else 1.0
    return float(color**0.55 * shape**0.35 * patch**0.10)


def _variation(lab: np.ndarray, axis: int) -> float:
    """Mean local spatial change measured over four LAB grid cells."""
    v = np.swapaxes(lab, 0, axis)
    return float(np.linalg.norm(v[4:] - v[:-4], axis=-1).mean())


def _relative_gate(actual: float, target: float) -> float:
    return min(1.0, actual / target) if target > 1e-6 else 1.0


def evidence(m: ScoreMeasurement, stage: int, cfg: ScorerConfig) -> dict[str, float]:
    """Extract scalar features from one pair of native images."""
    if not math.isfinite(m.non_blank_ratio):
        raise RoboPaintError("invalid_reward", "Non-finite ink ratio", retryable=False)
    parts = {
        "non_blank_ratio": m.non_blank_ratio,
        "white_paper_gate": float(m.non_blank_ratio < NON_BLANK_THRESHOLD),
    }
    if parts["white_paper_gate"]:
        return parts
    c, r = m.canvas_lab, m.target_lab
    if not all(np.isfinite(x).all() for x in (c, r, m.dino, m.siglip_cosine)):
        raise RoboPaintError(
            "invalid_reward", "Non-finite image evidence", retryable=False
        )
    lab = np.exp(-np.linalg.norm(c - r, axis=-1) / cfg.tau_lab)
    parts.update(
        lab_global=float(lab.mean()),
        dino_global=float(m.dino.mean()),
        siglip_cosine=float(m.siglip_cosine),
    )
    if stage == 3:
        mass_c = float(_ink_mass(c, _PAPER_LAB).mean())
        mass_r = float(_ink_mass(r, _PAPER_LAB).mean())
        x = _relative_gate(_variation(c, 1), 0.25 * _variation(r, 1))
        y = _relative_gate(_variation(c, 0), 0.25 * _variation(r, 0))
        coverage = _relative_gate(mass_c, mass_r)
        parts.update(
            ink_coverage=coverage,
            variation_x=x,
            variation_y=y,
            spatial_gate=(x * y) ** 0.25 * coverage**0.5,
            structure=structure_component(m),
        )
        return parts
    support = m.subject if stage == 2 else None
    background = _subject_background(r, support)
    cm, rm = _ink_mass(c, background), _ink_mass(r, background)
    if stage == 2:
        cm *= _ink_mass(c, _PAPER_LAB)
        rm *= _ink_mass(r, _PAPER_LAB)
    target, marked = rm > 0.5, cm > 0.5
    rec, prec, soft = (
        _soft_subject(c, r, target, marked, cfg)
        if target.any() and marked.any()
        else (0.0, 0.0, 0.0)
    )
    area = float(rm.sum())
    match = target | marked
    parts.update(
        subject_recall=rec,
        subject_precision=prec,
        subject_soft_f1=soft,
        area_ratio=float(cm.sum()) / area if area else 0.0,
        subject_lab=float(lab[match].mean()) if match.any() else 0.0,
        dino_subject=_dino_mask_mean(m.dino, match),
    )
    return parts


def combine(parts: dict[str, float], stage: int, cfg: ScorerConfig) -> dict[str, Any]:
    """Apply the normalized geometric weights and the independent penalty."""
    p = dict(parts)
    reward = 0.0
    if not p["white_paper_gate"]:
        sig = float(
            np.clip(
                (p["siglip_cosine"] - cfg.siglip_bias) / (1 - cfg.siglip_bias), 0, 1
            )
        )
        if stage == 3:
            w = cfg.structure_weight
            weights = {
                "lab_global": 0.375 * (1 - w),
                "dino_global": 0.375 * (1 - w),
                "siglip": 0.25 * (1 - w),
                "structure": w,
            }
            factor = p["spatial_gate"]
        else:
            s = cfg.semantic_stage1 if stage == 1 else cfg.semantic_stage2
            weights = {
                "subject_soft_f1": 0.65 * (1 - s),
                "subject_lab": 0.15 * (1 - s),
                "dino_subject": 0.20 * (1 - s),
                "siglip": s,
            }
            excess = math.log(
                max(p["area_ratio"], cfg.area_tolerance) / cfg.area_tolerance
            )
            factor = math.exp(-cfg.area_slope * excess**2)
            p["area_penalty"] = factor
        p["siglip"] = sig
        p.update({"weight_" + name: weight for name, weight in weights.items()})
        reward = factor * math.prod(
            p[name] ** weight for name, weight in weights.items() if weight
        )
    return {
        "reward": float(np.clip(reward, 0, 1)),
        "reward_components": p,
        "scorer_version": cfg.version,
    }


class RoboPaintScorer:
    """Load pinned DINOv2 and SigLIP encoders on the dedicated reward device."""

    config = SCORER_CONFIG
    scorer_version = config.version

    def __init__(
        self,
        device: str = "cuda",
        *,
        dino_model: str,
        siglip_model: str,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, Dinov2Model, SiglipVisionModel

        self._torch = torch
        self._device = torch.device(device)
        self._dtype = torch.float16 if self._device.type == "cuda" else torch.float32

        self._dino_processor = AutoImageProcessor.from_pretrained(
            dino_model, use_fast=False, local_files_only=True
        )
        self._siglip_processor = AutoImageProcessor.from_pretrained(
            siglip_model, use_fast=False, local_files_only=True
        )
        self._dino = Dinov2Model.from_pretrained(dino_model, local_files_only=True)
        self._dino = self._dino.to(device=self._device, dtype=self._dtype).eval()
        self._siglip = SiglipVisionModel.from_pretrained(
            siglip_model, local_files_only=True
        )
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
        siglip_inputs = self._siglip_processor(
            images=pair, return_tensors="pt", do_resize=True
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
        if stage is None:
            stage = 2 if subject_mask is not None else 3
        measurement = self.measure(canvas, reference, subject_mask, stage=stage)
        return combine(evidence(measurement, stage, self.config), stage, self.config)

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
