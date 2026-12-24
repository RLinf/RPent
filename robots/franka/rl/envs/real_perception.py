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
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from robots.franka.rl import geometry
from robots.franka.rl.perception import MIN_REGION_POINTS, RecordedPerception
from robots.franka.rl.sim2real import erode_mask, filter_robust_points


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

    def _mask_for_back_project(
        self, mask: np.ndarray, z_range_m: list[float] | None
    ) -> np.ndarray:
        """Match segment erosion unless the caller selects an explicit height band."""
        if z_range_m is not None:
            return mask
        return erode_mask(mask, self._sim2real_cfg.mask_erode_px)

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
        cfg = self._sim2real_cfg
        if cfg.robust_point_filter and len(points) >= MIN_REGION_POINTS:
            points = filter_robust_points(
                points, mad_sigma=cfg.mad_sigma, min_keep=MIN_REGION_POINTS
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
