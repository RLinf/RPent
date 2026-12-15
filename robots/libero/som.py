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

"""RGB-D tabletop foreground Set-of-Mark (SoM) segmentation and grid overlay."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, label

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 89, 94), (25, 130, 196), (138, 201, 38), (255, 202, 58), (106, 76, 147),
    (0, 187, 249), (241, 91, 181), (0, 245, 212), (255, 146, 76), (82, 183, 136),
)


def _valid_eef(eef_pos: Sequence[float] | np.ndarray | None) -> np.ndarray | None:
    if eef_pos is None:
        return None
    arr = np.asarray(eef_pos, dtype=float)
    return arr[:3] if arr.shape[0] >= 3 and np.isfinite(arr[:3]).all() else None


def hovering_arm_mask(world: np.ndarray, eef_pos: Any, *, radius_m: float = 0.20) -> np.ndarray | None:
    """Return boolean mask of the hovering wrist/forearm column above ``eef_pos``."""
    if (init_eef := _valid_eef(eef_pos)) is None:
        return None
    return np.isfinite(world).all(axis=2) & (world[..., 2] >= float(init_eef[2]) - 0.07) & (np.hypot(world[..., 0] - float(init_eef[0]), world[..., 1] - float(init_eef[1])) <= float(radius_m))


def _workspace_mask(world: np.ndarray, finite: np.ndarray, eef_pos: Sequence[float] | None, *, radius_m: float = 0.85) -> np.ndarray:
    if not finite.any():
        return finite
    ax, ay = (float(eef[0]), float(eef[1])) if (eef := _valid_eef(eef_pos)) is not None else tuple(float(v) for v in np.median(world[finite, :2], axis=0))
    return finite & (np.hypot(world[..., 0] - ax, world[..., 1] - ay) <= radius_m)


def _estimate_table_z(world: np.ndarray, finite: np.ndarray, eef_pos: Sequence[float] | None) -> float | None:
    if not finite.any():
        return None
    region = _workspace_mask(world, finite, eef_pos)
    z_cand = world[region & (world[..., 2] < float(eef[2]) - 0.08), 2] if (eef := _valid_eef(eef_pos)) is not None else np.empty(0, dtype=np.float32)
    if z_cand.size < 200:
        z_cand = world[region, 2]
    if z_cand.size < 32:
        z_cand = world[finite, 2]
    if not z_cand.size:
        return None
    z_min, z_max = np.percentile(z_cand, [2, 98])
    if z_max - z_min < 0.01 or (bins := np.arange(z_min - 0.005, z_max + 0.015, 0.01)).size < 2:
        return float(np.median(z_cand))
    hist, edges = np.histogram(z_cand, bins=bins)
    mode_c = 0.5 * float(edges[idx := int(np.argmax(hist))] + edges[idx + 1])
    band = z_cand[np.abs(z_cand - mode_c) <= 0.008]
    return float(np.median(band)) if band.size >= max(16, int(0.05 * z_cand.size)) else float(np.percentile(z_cand, 20))


def build_tabletop_som(
    rgb_hi: np.ndarray, world_hi: np.ndarray, eef_pos: Sequence[float] | None = None, *, max_regions: int = 20
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a tabletop foreground Set-of-Mark + coordinate grid overlay from RGB-D."""
    rgb, world = np.asarray(rgb_hi, dtype=np.uint8).copy(), np.asarray(world_hi, dtype=np.float32)
    height, width = rgb.shape[:2]
    finite = np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
    if world.shape[:2] != (height, width) or world.shape[2] < 3 or (table_z := _estimate_table_z(world, finite, eef_pos)) is None:
        return rgb, {"table_z": None, "image_size": [height, width], "regions": []}

    fg = _workspace_mask(world, finite, eef_pos) & (world[..., 2] >= table_z + 0.006) & (world[..., 2] <= table_z + 0.45)
    if (arm_mask := hovering_arm_mask(world, eef_pos)) is not None:
        fg = fg & ~arm_mask
    fg_sep = fg.copy()
    fg_sep[1:, :] &= np.linalg.norm(world[1:, :] - world[:-1, :], axis=2) <= 0.015
    fg_sep[:, 1:] &= np.linalg.norm(world[:, 1:] - world[:, :-1], axis=2) <= 0.015

    labeled, n_comp = label(fg_sep)
    scale = (height * width) / float(1024 * 1024)
    min_area, max_area = max(12, int(round(250 * scale))), max(13, int(round(180_000 * scale)))
    raw_regions: list[dict[str, Any]] = []
    for cid in range(1, n_comp + 1):
        comp_mask = labeled == cid
        if not (min_area <= (area := int(comp_mask.sum())) <= max_area):
            continue
        pixels, pts = np.argwhere(comp_mask), world[comp_mask].astype(np.float64)
        nearest_idx = int(np.argmin(np.square(pixels - np.median(pixels, axis=0)).sum(axis=1)))
        r0, c0 = pixels.min(axis=0)
        r1, c1 = pixels.max(axis=0)
        xy_lo, xy_hi = np.percentile(pts[:, :2], [5, 95], axis=0)
        raw_regions.append({
            "point": [int(pixels[nearest_idx, 0]), int(pixels[nearest_idx, 1])],
            "bbox": [int(r0), int(c0), int(r1), int(c1)],
            "world_xyz": [round(float(v), 4) for v in np.median(pts, axis=0)],
            "span_xy_m": [round(float(v), 4) for v in (xy_hi - xy_lo)],
            "height_m": round(float(np.percentile(pts[:, 2], 95) - table_z), 4),
            "area_px": area,
            "_mask": comp_mask,
        })

    kept = sorted(sorted(raw_regions, key=lambda r: r["area_px"], reverse=True)[:max_regions], key=lambda r: (r["point"][0], r["point"][1]))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw, font = ImageDraw.Draw(overlay), ImageFont.load_default()
    step_g = max(64, int(round(min(height, width) / 8 / 32.0) * 32))
    for col in range(step_g, width, step_g):
        draw.line([(col, 0), (col, height)], fill=(255, 255, 255, 70), width=1)
        draw.rectangle([col + 2, 2, col + 32, 16], fill=(0, 0, 0, 140))
        draw.text((col + 4, 3), str(col), fill=(255, 255, 255, 220), font=font)
    for row in range(step_g, height, step_g):
        draw.line([(0, row), (width, row)], fill=(255, 255, 255, 70), width=1)
        draw.rectangle([2, row + 2, 32, row + 16], fill=(0, 0, 0, 140))
        draw.text((4, row + 3), str(row), fill=(255, 255, 255, 220), font=font)

    out_arr = np.array(Image.fromarray(rgb).convert("RGBA"))
    regions_out: list[dict[str, Any]] = []
    for idx, region in enumerate(kept, start=1):
        color, comp_mask = _PALETTE[(idx - 1) % len(_PALETTE)], region.pop("_mask")
        if (contour := binary_dilation(comp_mask, iterations=2) & ~comp_mask).any():
            out_arr[contour, :3], out_arr[contour, 3] = color, 255
        region["id"] = idx
        regions_out.append(region)

    canvas = Image.alpha_composite(Image.fromarray(out_arr, mode="RGBA"), overlay)
    draw_top = ImageDraw.Draw(canvas)
    for region in regions_out:
        idx, (row, col), color = region["id"], region["point"], _PALETTE[(region["id"] - 1) % len(_PALETTE)]
        draw_top.line([(col - 5, row), (col + 5, row)], fill=(255, 255, 255, 255), width=2)
        draw_top.line([(col, row - 5), (col, row + 5)], fill=(255, 255, 255, 255), width=2)
        r0, c0, _, _ = region["bbox"]
        bx, by = max(2, min(width - 28, c0 if col - c0 > 14 else col + 4)), max(2, min(height - 18, r0 if row - r0 > 14 else row - 16))
        draw_top.rectangle([bx, by, bx + 26, by + 15], fill=(15, 15, 15, 210), outline=(*color, 255), width=1)
        draw_top.text((bx + 3, by + 2), f"[{idx}]", fill=(255, 255, 255, 255), font=font)

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8), {"table_z": round(float(table_z), 4), "image_size": [height, width], "regions": regions_out}
