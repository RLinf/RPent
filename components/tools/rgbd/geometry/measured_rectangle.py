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

"""Fit rectangular faces from measured planar boundaries in the primary image."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    find_objects,
    label,
)
from scipy.spatial import ConvexHull, QhullError

from components.tools.rgbd.geometry.depth_foreground import local_depth_range
from components.tools.rgbd.geometry.geometry import _basis

_PLANE_TOLERANCE_M = 0.0013


def _span(values):
    return float(np.ptp(values)) if len(values) else 0.0


def _directions(xy):
    hull = ConvexHull(xy)
    vertices = xy[hull.vertices]
    edge = np.roll(vertices, -1, axis=0) - vertices
    axes = edge / np.maximum(np.linalg.norm(edge, axis=1)[:, None], 1e-12)
    cross = np.stack((-axes[:, 1], axes[:, 0]), axis=1)
    areas = np.ptp(vertices @ axes.T, axis=0) * np.ptp(vertices @ cross.T, axis=0)
    idx = int(np.argmin(areas))
    return np.stack((axes[idx], cross[idx]), axis=1), hull.volume / max(
        areas[idx], 1e-12
    )


def _clipped_bounds(roof, contour, valid, world, plane, camera, axes, bounds, pitch):
    """Locate each clipped face side using a continuous, in-frame depth transition."""
    origin, normal = plane
    # Leave room for all four neighbors, even at the boundary of the working crop.
    rows, cols = np.nonzero(contour[1:-1, 1:-1])
    rows, cols = rows + 1, cols + 1
    uv = (world[rows, cols] - origin) @ axes
    neighbors = (rows[:, None] + [-1, 1, 0, 0], cols[:, None] + [0, 0, -1, 1])
    rays = np.where(valid[neighbors][..., None], world[neighbors] - camera, 0.0)
    # Compare pixel positions on the fitted plane. A depth jump alone can also
    # come from an occluder or a neighbor on the inward side of the contour.
    plane_distance = (origin - camera) @ normal
    denominator = rays @ normal
    scale = np.divide(
        plane_distance,
        denominator,
        out=np.zeros_like(denominator),
        where=abs(denominator) > 1e-9,
    )
    step = (camera - origin + rays * scale[..., None]) @ axes - uv[:, None, :]
    measured = valid[neighbors] & (scale > 0)
    neighbor_height = denominator - plane_distance
    below = measured & (neighbor_height < -_PLANE_TOLERANCE_M)
    above = measured & (neighbor_height > _PLANE_TOLERANCE_M)

    refined = bounds.copy()
    supported = np.zeros((2, 2), dtype=bool)
    used = np.zeros(len(rows), dtype=bool)
    size = bounds[1] - bounds[0]
    if min(size) < 10 * pitch:
        return refined, supported, 0
    for axis in range(2):
        tangent = 1 - axis
        along = uv[:, tangent] - bounds[0, tangent]
        interior = (along > 3 * pitch) & (along < size[tangent] - 3 * pitch)
        for end, sign in enumerate((-1, 1)):
            outward = sign * step[:, :, axis] > 0.15 * pitch
            near = abs(uv[:, axis] - bounds[end, axis]) < max(
                4 * pitch, 0.012 * size[axis]
            )
            side = (
                interior
                & near
                & (outward & below).any(axis=1)
                & ~(outward & above).any(axis=1)
            )
            if not side.any():
                continue
            offset = np.median(uv[side, axis])
            side &= abs(uv[:, axis] - offset) <= max(1.5 * pitch, 0.003 * size[axis])
            # Distributed points on one line establish a side. Two isolated
            # clusters near opposite corners can have the same overall span.
            counts, _ = np.histogram(along[side], bins=16, range=(0, size[tangent]))
            runs = np.lib.stride_tricks.sliding_window_view(counts >= 2, 4)
            if runs.all(axis=1).any():
                supported[end, axis] = True
                refined[end, axis] = np.median(uv[side, axis])
                used |= side
    return refined, supported, int((used & ~roof[rows, cols]).sum())


def observed_face(observation, region, *, object_mask, plane):
    """Measure rectangular sides on the selected object plane."""
    up = observation.up_direction
    if up is None or observation.camera_to_world is None:
        return None
    origin, n = plane
    if n @ up < 0.91:
        return None
    boxes = find_objects(region, max_label=1)
    if not boxes or boxes[0] is None:
        return None
    y, x = boxes[0]
    H, W = region.shape
    pad = max(12, round(0.65 * max(y.stop - y.start, x.stop - x.start)))
    sl = np.s_[
        max(0, y.start - pad) : min(H, y.stop + pad),
        max(0, x.start - pad) : min(W, x.stop + pad),
    ]
    world = observation.world_xyz[sl]
    valid = observation.valid_mask[sl]
    h = (world - origin) @ n
    optical = (
        world - observation.camera_to_world[:3, 3]
    ) @ observation.camera_to_world[:3, 2]
    aligned = valid & (abs(h) < _PLANE_TOLERANCE_M)
    jump = local_depth_range(optical, valid)
    interior = aligned & (jump < 0.008) & object_mask[sl]
    cc, count = label(interior)
    if not count:
        return None
    weights = np.bincount(cc[region[sl]], minlength=count + 1)
    weights[0] = 0
    if weights.max() < 20:
        return None
    core = cc == weights.argmax()
    roof = binary_dilation(
        core,
        iterations=2,
        mask=aligned & region[sl],
    )
    if roof.sum() > max(70, region.sum() * 4.0):
        return None
    basis = np.stack(_basis(n), axis=1)
    pts = world[roof]
    xy = (pts - origin) @ basis
    try:
        rot, fill = _directions(xy)
    except QhullError:
        return None
    if fill < 0.66:
        return None
    axes = basis @ rot
    uv = (world - origin) @ axes
    bounds = np.quantile(uv[roof], [0.0005, 0.9995], axis=0)
    size = bounds[1] - bounds[0]
    pitches = np.r_[
        np.linalg.norm(np.diff(world, axis=0)[roof[1:] & roof[:-1]], axis=1),
        np.linalg.norm(np.diff(world, axis=1)[roof[:, 1:] & roof[:, :-1]], axis=1),
    ]
    if not len(pitches):
        return None
    pitch = float(np.median(pitches))
    if min(size) < max(0.002, 4 * pitch):
        return None
    rows, cols = np.indices(roof.shape)
    in_frame = (
        (rows + sl[0].start > 1)
        & (rows + sl[0].start < H - 2)
        & (cols + sl[1].start > 1)
        & (cols + sl[1].start < W - 2)
    )
    near = distance_transform_edt(~roof, return_distances=False, return_indices=True)
    outside = binary_dilation(roof, iterations=3) & ~roof & valid
    foreground = outside & (optical[tuple(near)] - optical > max(0.009, 5 * pitch))
    # A side needs an observed transition off the face. A depth dropout leaves it unknown.
    physical = roof & in_frame & binary_dilation(outside & ~aligned)
    physical &= ~binary_dilation(foreground, iterations=3)
    edge = uv[physical]
    edge_tolerance = np.maximum(1.8 * pitch, 0.012 * size)
    # An ellipse fills pi/4 of its enclosing box and touches all four sides.
    # If the footprint fits that area as well as a rectangle's, require a
    # physical boundary sample near two adjoining sides.
    if fill <= (1 + np.pi / 4) / 2:
        side_distance = np.minimum(abs(edge - bounds[0]), abs(edge - bounds[1]))
        near_corner = side_distance <= np.minimum(edge_tolerance, 0.1 * size)
        if not near_corner.all(axis=1).any():
            return None
    image_borders = [
        name
        for name, reached in (
            ("left", sl[1].start == 0 and roof[:, :2].any()),
            ("right", sl[1].stop == W and roof[:, -2:].any()),
            ("top", sl[0].start == 0 and roof[:2].any()),
            ("bottom", sl[0].stop == H and roof[-2:].any()),
        )
        if reached
    ]
    # Both edge checks sample at most one pixel beyond the connected top face.
    extended = binary_dilation(roof, mask=aligned)
    adjacent = 0
    if image_borders:
        contour = extended & ~binary_erosion(extended) & in_frame
        bounds, supported, adjacent = _clipped_bounds(
            roof,
            contour,
            valid,
            world,
            plane,
            observation.camera_to_world[:3, 3],
            axes,
            bounds,
            pitch,
        )
    else:
        supported = np.zeros((2, 2), dtype=bool)
        for d in range(2):
            tangent = 1 - d
            # Corners alone can belong to either of their adjoining sides.
            side = (edge[:, tangent] > bounds[0, tangent] + edge_tolerance[tangent]) & (
                edge[:, tangent] < bounds[1, tangent] - edge_tolerance[tangent]
            )
            for j in range(2):
                sel = side & (abs(edge[:, d] - bounds[j, d]) < edge_tolerance[d])
                supported[j, d] = (
                    sel.sum() >= 3 and _span(edge[sel, tangent]) >= 0.17 * size[tangent]
                )
    center = origin + np.mean(bounds, axis=0) @ axes.T
    face = {
        "axes": axes,
        "bounds": bounds,
        "supported": supported,
        "center": center,
        "sizes": bounds[1] - bounds[0],
        "clipped": bool(image_borders),
        "image_borders": image_borders,
        "pitch": pitch,
        "n_support": int(roof.sum()),
        "adjacent_edge_samples": adjacent,
    }
    if not image_borders and supported.sum() == 3:
        rows, cols = np.nonzero(extended & ~object_mask[sl])
        face["coplanar_neighbors_rc"] = (rows + sl[0].start, cols + sl[1].start)
    return face


def refit_missing_side(observation, mask, plane, face):
    """Test a one-pixel band along the unsupported side with the same four-edge checks."""
    rr, cc = face["coplanar_neighbors_rc"]
    if not len(rr):
        return face
    end, axis = np.argwhere(~face["supported"])[0]
    tangent = 1 - axis
    uv = (observation.world_xyz[rr, cc] - plane[0]) @ face["axes"]
    bounds = face["bounds"]
    margin = 3 * face["pitch"]
    near_side = (
        (abs(uv[:, axis] - bounds[end, axis]) < margin)
        & (uv[:, tangent] >= bounds[0, tangent] - margin)
        & (uv[:, tangent] <= bounds[1, tangent] + margin)
    )
    if not near_side.any():
        return face
    # Only this plane's fit can use the neighboring depth samples. Keep the
    # original instance mask as the object reference for the second fit.
    fit_region = mask.copy()
    fit_region[rr[near_side], cc[near_side]] = True
    other = observed_face(observation, fit_region, object_mask=mask, plane=plane)
    if (
        other is None
        or other["clipped"]
        or not other["supported"].all()
        or np.linalg.norm(other["center"] - face["center"]) > margin
    ):
        return face
    other["adjacent_edge_samples"] = int(near_side.sum())
    return other
