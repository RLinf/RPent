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

"""Estimate the plane of the upper circular rim from calibrated RGB-D samples."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from components.tools.rgbd.geometry.geometry import _basis


def _ridge_center(points, normal, *, tolerance=0.0025):
    """Fit the center of the measured ridge with equal weight per azimuth."""
    if len(points) < 7:
        return None
    origin = np.median(points, axis=0)
    axes = np.stack(_basis(normal), axis=1)
    xy = (points - origin) @ axes
    rng = np.random.default_rng(19)
    samples = rng.integers(len(xy), size=(320, 3))
    a, b, c = xy[samples].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    ok = abs(det) > 1e-8
    if not ok.any():
        return None
    ab, ac, a, det = ab[ok], ac[ok], a[ok], det[ok]
    vb, vc = (ab * ab).sum(axis=1) / 2, (ac * ac).sum(axis=1) / 2
    centers = (
        a
        + np.stack(
            (vb * ac[:, 1] - vc * ab[:, 1], vc * ab[:, 0] - vb * ac[:, 0]), axis=1
        )
        / det[:, None]
    )
    radii = np.linalg.norm(a - centers, axis=1)
    span = max(np.ptp(xy, axis=0))
    residual = abs(
        np.linalg.norm(xy[None, :, :] - centers[:, None, :], axis=2) - radii[:, None]
    )
    support = np.maximum(0, 1 - (residual / tolerance) ** 2).sum(axis=1)
    support[(radii > span * 1.3) | (radii < span * 0.12)] = 0
    k = np.argmax(support)
    if support[k] < 5:
        return None
    active = residual[k] < tolerance * 1.75
    out = least_squares(
        lambda p: np.linalg.norm(xy[active] - p[:2], axis=1) - p[2],
        [*centers[k], radii[k]],
        loss="soft_l1",
        f_scale=0.0009,
    )
    if not out.success or not np.isfinite(out.x).all() or out.x[2] <= 0:
        return None
    return origin + axes @ out.x[:2]


def _plane(points, up, tol=0.002):
    if len(points) < 6:
        return None
    rng = np.random.default_rng(37)
    s = points[rng.integers(len(points), size=(180, 3))]
    normals = np.cross(s[:, 1] - s[:, 0], s[:, 2] - s[:, 0])
    length = np.linalg.norm(normals, axis=1)
    ok = length > 1e-8
    if not ok.any():
        return None
    s, normals = s[ok], normals[ok] / length[ok, None]
    offsets = (normals * s[:, 0]).sum(axis=1)
    sampled = points[:: max(1, len(points) // 1300)]
    residual = abs(sampled @ normals.T - offsets)
    counts = (residual < tol).sum(axis=0)
    counts[abs(normals @ up) < 0.52] = 0
    k = np.argmax(counts)
    if counts[k] < 5:
        return None
    good = abs(points @ normals[k] - offsets[k]) < tol
    origin = np.mean(points[good], axis=0)
    normal = np.linalg.svd(points[good] - origin, full_matrices=False)[2][-1]
    if normal @ up < 0:
        normal = -normal
    return origin, normal


def upper_rim_plane(
    points: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate the rim plane from the outermost high samples around the object."""
    normal = up.copy()
    center = np.median(points, axis=0)
    for _ in range(4):
        axes = np.stack(_basis(normal), axis=1)
        flat = (points - center) @ axes
        angles = np.arctan2(flat[:, 1], flat[:, 0])
        groups = np.minimum(71, ((angles + np.pi) * (72 / (2 * np.pi))).astype(int))
        height = (points - center) @ normal
        radial = np.linalg.norm(flat, axis=1)
        ridge = []
        # Even a one-pixel rim can sit above a well-sampled recessed face.
        tops = np.full(72, -np.inf)
        np.maximum.at(tops, groups, height)
        band = np.flatnonzero(height >= tops[groups] - 0.0012)
        for group in np.unique(groups[band]):
            idx = band[groups[band] == group]
            ridge.append(points[idx[np.argmax(radial[idx])]])
        ridge = np.asarray(ridge)
        plane = _plane(ridge, up)
        if plane is None:
            return None
        origin, normal = plane
        ridge = ridge[abs((ridge - origin) @ normal) < 0.0035]
        center = _ridge_center(ridge, normal)
        if center is None:
            return None
        center -= normal * ((center - origin) @ normal)
    return center, normal
