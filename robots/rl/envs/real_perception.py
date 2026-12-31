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

"""Table-relative surface estimates for physical robot cameras."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from robots.rl import geometry
from robots.rl.perception import MIN_REGION_POINTS, RecordedPerception


def erode_mask(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Lightly erode a 2D boolean mask to shed RealSense flying-pixel edges.

    Falls back to the original mask if erosion would leave too few pixels.
    """
    if pixels <= 0 or mask.ndim != 2 or not mask.any():
        return mask
    eroded = binary_erosion(mask, iterations=int(pixels))
    return eroded if int(eroded.sum()) >= 12 else mask


def filter_robust_points(
    points: np.ndarray, *, mad_sigma: float = 3.5, min_keep: int = 8
) -> np.ndarray:
    """Reject 3D depth flying-pixel outliers via per-axis Median Absolute Deviation."""
    if len(points) < max(min_keep, 10):
        return points
    med = np.median(points, axis=0)
    abs_dev = np.abs(points - med)
    mad = np.median(abs_dev, axis=0)
    # 1.4826 scales MAD to Gaussian std; clamp floor to 5 mm so tight flat planes survive.
    scale = np.maximum(1.4826 * mad, 0.005)
    keep = np.all(abs_dev <= float(mad_sigma) * scale, axis=1)
    return points[keep] if int(keep.sum()) >= min_keep else points


def _footprint_center(points: np.ndarray) -> np.ndarray | None:
    """Use 3D connectivity for membership, original samples for the XY extent."""
    # A sparse voxel grid avoids building a neighbour graph over every pixel.
    # 1 cm cells are used only for grouping, never to round the returned pose.
    cells = np.floor(points / 0.010).astype(np.int64)
    cells -= cells.min(axis=0)
    shape = cells.max(axis=0) + 1
    keys = np.ravel_multi_index(cells.T, shape)
    occupied, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    grid = np.column_stack(np.unravel_index(occupied, shape))

    # Bound the graph and stop isolated flying pixels from bridging two objects.
    dense = counts >= len(points) / 1024
    nodes = grid[dense]
    if not len(nodes):
        return None
    # Bridge small depth holes between faces. Vote by original point count,
    # so a diffuse background cannot win by occupying more cells.
    tree = cKDTree(nodes)
    graph = tree.sparse_distance_matrix(tree, 3, output_type="coo_matrix")
    _, labels = connected_components(graph, directed=False)
    support = np.bincount(labels, weights=counts[dense])
    if support.max() <= len(points) / 2:
        return None
    main = nodes[labels == support.argmax()]
    # Restore sparse samples immediately adjacent to the selected component.
    if len(main) == len(grid):
        footprint = points[:, :2]
    else:
        keep = cKDTree(main).query(grid)[0] <= 1.5
        footprint = points[keep[inverse.ravel()], :2]
    low, high = np.percentile(footprint, [5, 95], axis=0)
    return (low + high) / 2


class TabletopPerception(RecordedPerception):
    """Keep the measured surface Z and estimate the footprint of raised objects."""

    center_min_height_m = 0.020
    mask_erode_px = 1
    mad_sigma: float | None = 3.5

    def _mask_for_back_project(
        self, mask: np.ndarray, z_range_m: list[float] | None
    ) -> np.ndarray:
        """Match segment erosion unless the caller selects an explicit height band."""
        if z_range_m is not None:
            return mask
        return erode_mask(mask, self.mask_erode_px)

    def _surface_sample(
        self, samples: np.ndarray, z_range_m: list[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        points = self._model_points(
            geometry.valid_points(samples, zero_is_invalid=False)
        )
        if z_range_m is not None:
            low, high = z_range_m
            points = points[(points[:, 2] >= low) & (points[:, 2] <= high)]
        if not len(points):
            return points, None

        # A densely sampled front wall can cause the per-axis MAD filter to
        # remove most of the top face. Preserve the pre-MAD extent for XY.
        unfiltered = points
        if self.mad_sigma is not None and len(points) >= MIN_REGION_POINTS:
            points = filter_robust_points(
                points, mad_sigma=self.mad_sigma, min_keep=MIN_REGION_POINTS
            )
        z = np.median(points[:, 2])
        center_xy = None
        table_z = self.coordinates.table_height_m
        if (
            table_z is not None
            and z - table_z >= self.center_min_height_m
            and len(points) >= 20
        ):
            center_xy = _footprint_center(unfiltered)
        if center_xy is None:
            center_xy = np.median(points[:, :2], axis=0)
        return points, np.array([*center_xy, z])
