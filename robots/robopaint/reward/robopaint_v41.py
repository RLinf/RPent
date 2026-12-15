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

"""Candidate RoboPaint scorer using shared frozen encoder and LAB evidence."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from robots.robopaint.reward import robopaint_scorer as v3
from robots.robopaint.reward.robopaint_scorer import _PAPER_LAB, LAB_COLOR_DELTA

STRUCTURE_WEIGHTS = (0.0, 0.10, 0.15, 0.20, 0.25)


@dataclass(frozen=True)
class CandidateConfig(v3.ScorerConfig):
    version: str = "robopaint-v4.1-minimal"
    tau_lab: float = 14.0
    tau_color: float = 22.0
    siglip_bias: float = 0.18
    structure_weight: float = 0.0
    area_tolerance: float = 1.25
    area_slope: float = 2.0
    semantic_stage1: float = 0.15
    semantic_stage2: float = 0.30

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.structure_weight not in STRUCTURE_WEIGHTS:
            raise ValueError("Structure weight must belong to the registered grid")
        if not (
            0 <= self.semantic_stage1 <= 0.20 and 0.25 <= self.semantic_stage2 <= 0.35
        ):
            raise ValueError("Semantic weights outside the registered stage bounds")
        if not (
            math.isfinite(self.area_tolerance)
            and self.area_tolerance >= 1.0
            and math.isfinite(self.area_slope)
            and self.area_slope > 0
        ):
            raise ValueError("Invalid excess-area penalty")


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
PALETTE_LAB = v3._srgb_to_lab(PALETTE_RGB)


def structure_component(m: v3.ScoreMeasurement) -> float:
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
    patch = v3._dino_mask_mean(m.dino, edge > edge.mean())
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


def evidence(
    m: v3.ScoreMeasurement, stage: int, cfg: CandidateConfig
) -> dict[str, float]:
    """Extract the candidate's scalar features from one pair of native images."""
    if not math.isfinite(m.non_blank_ratio):
        raise v3.RoboPaintError(
            "invalid_reward", "Non-finite ink ratio", retryable=False
        )
    parts = {
        "non_blank_ratio": m.non_blank_ratio,
        "white_paper_gate": float(m.non_blank_ratio < v3.NON_BLANK_THRESHOLD),
    }
    if parts["white_paper_gate"]:
        return parts
    c, r = m.canvas_lab, m.target_lab
    if not all(np.isfinite(x).all() for x in (c, r, m.dino, m.siglip_cosine)):
        raise v3.RoboPaintError(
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
        v3._soft_subject(c, r, target, marked, cfg)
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
        dino_subject=v3._dino_mask_mean(m.dino, match),
    )
    return parts


def combine(
    parts: dict[str, float], stage: int, cfg: CandidateConfig
) -> dict[str, Any]:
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


class CandidateScorer(v3.RoboPaintScorer):
    """Use the registered candidate configuration with the frozen encoder pipeline."""

    def __init__(
        self,
        device: str = "cuda",
        *,
        dino_model: str = v3.DINO_MODEL,
        siglip_model: str = v3.SIGLIP_MODEL,
        local_files_only: bool = False,
        config: CandidateConfig | None = None,
    ) -> None:
        super().__init__(
            device,
            dino_model=dino_model,
            siglip_model=siglip_model,
            local_files_only=local_files_only,
            config=config or CandidateConfig(),
        )

    def score(
        self,
        canvas: bytes,
        reference: bytes,
        subject_mask: bytes | None = None,
        *,
        stage: int | None = None,
    ) -> dict[str, Any]:
        if stage is None:
            stage = 2 if subject_mask is not None else 3
        m = self.measure(canvas, reference, subject_mask, stage=stage)
        return combine(evidence(m, stage, self.config), stage, self.config)
