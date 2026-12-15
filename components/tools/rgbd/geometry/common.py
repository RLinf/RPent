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

"""Robot-agnostic RGB-D manipulation geometry extracted from depth and segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt


@dataclass(frozen=True)
class GripperGeometry:
    """Kinematic footprint and engagement tolerances of a parallel-jaw gripper."""

    gripper_max_open_m: float = 0.08
    finger_length_m: float = 0.045
    finger_engage_m: float = 0.012
    palm_half_width_m: float = 0.065
    palm_half_x_m: float = 0.042
    palm_half_y_m: float = 0.113
    palm_clearance_z_m: float = 0.030
    wrist_clearance_height_m: float = 0.20


DEFAULT_GRIPPER = GripperGeometry()
_RIM_OBSTACLE_TILT_DEG = 15.0


@dataclass(frozen=True)
class PullGeometry:
    """Measured vertical panel front, handle anchor, outward pull axis, and protrusion."""

    surface: np.ndarray
    handle: np.ndarray
    axis: np.ndarray
    protrusion: float


def finite_points(points: np.ndarray) -> np.ndarray:
    """Filter out NaN/inf and origin dummy rows from an (N, 3) point array."""
    pts = np.asarray(points, dtype=np.float64)
    return pts[np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 1e-6)]


def world_patch(world: np.ndarray, point: Sequence[int], radius: int) -> np.ndarray:
    """Extract a flattened RGB-D world patch around ``[row, col]``."""
    row, col = int(point[0]), int(point[1])
    height, width = world.shape[:2]
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError("Selected pixel is outside the calibrated image")
    return world[
        max(0, row - radius) : row + radius + 1,
        max(0, col - radius) : col + radius + 1,
    ].reshape(-1, 3).astype(np.float64)


def estimate_support_height(
    mask: np.ndarray, world_map: np.ndarray, rows: np.ndarray, cols: np.ndarray, top_z: float
) -> float | None:
    """Estimate a horizontal support surface from pixels immediately supporting a mask."""
    span_px = int(min(np.ptp(rows), np.ptp(cols)))
    ring_px = max(2, min(8, int(round(span_px * 0.08))))
    h, w = mask.shape[:2]
    r0, r1 = max(0, int(rows.min()) - ring_px), min(h, int(rows.max()) + ring_px + 1)
    c0, c1 = max(0, int(cols.min()) - ring_px), min(w, int(cols.max()) + ring_px + 1)
    sub_mask = mask[r0:r1, c0:c1]
    ring_mask = binary_dilation(sub_mask, structure=np.ones((2 * ring_px + 1, 2 * ring_px + 1), dtype=bool)) & ~sub_mask
    ring_valid = finite_points(world_map[r0:r1, c0:c1][ring_mask])
    if len(ring_valid) >= 20:
        obj_valid = finite_points(world_map[r0:r1, c0:c1][sub_mask])
        max_support_z = top_z - 0.006
        if len(obj_valid):
            max_support_z = min(max_support_z, float(np.percentile(obj_valid[:, 2], 10)) + 0.025)
        below = ring_valid[ring_valid[:, 2] <= max_support_z, 2]
        if below.size >= 20:
            min_cluster, bin_w, best_plane_z = max(20, int(round(below.size * 0.20))), 0.004, None
            for b in np.unique(np.floor(below / bin_w).astype(int)):
                cluster = below[np.abs(below - (int(b) + 0.5) * bin_w) <= 0.003]
                if cluster.size >= min_cluster:
                    pz = float(np.median(cluster))
                    if best_plane_z is None or pz > best_plane_z:
                        best_plane_z = pz
            if best_plane_z is not None:
                return best_plane_z

    margin = max(2, int(round(min(np.ptp(rows), np.ptp(cols)) * 0.2)))
    for padding in (margin, 2 * margin):
        rs = slice(max(0, rows.min() - padding), rows.max() + padding + 1)
        cs = slice(max(0, cols.min() - padding), cols.max() + padding + 1)
        heights = finite_points(world_map[rs, cs][~mask[rs, cs]])[:, 2]
        if heights.size >= 20:
            low = np.percentile(heights, 25)
            plane = heights[np.abs(heights - low) <= 0.002]
            if low <= top_z - 0.004 and plane.size >= max(20, heights.size * 0.25):
                return float(np.median(plane))
    return None


def extract_mask_body(mask: np.ndarray, world: np.ndarray) -> dict[str, Any] | None:
    """Extract inset depth samples, center, rim height, and support height for a mask."""
    plausible = mask & np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
    pixels = np.argwhere(plausible)
    if not pixels.size:
        return None
    extent = np.ptp(pixels, axis=0)
    if extent.min() > 64:
        # Masks can include background at the silhouette; restrict to interior depth.
        inset = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        interior = plausible & (inset >= extent.min() / 64)
        if interior.any():
            plausible = interior
            pixels = np.argwhere(plausible)
    samples = world[plausible].astype(np.float64)
    rim_z = float(np.percentile(samples[:, 2], 90))
    rows, cols = np.where(mask)
    table_z = estimate_support_height(mask, world, rows, cols, rim_z)
    if table_z is None:
        table_z = float(np.percentile(samples[:, 2], 10))
    return {
        "mask": mask, "plausible": plausible, "pixels": pixels, "samples": samples,
        "extent": extent, "body_xyz": np.median(samples, axis=0), "rim_z": rim_z, "table_z": float(table_z),
    }
