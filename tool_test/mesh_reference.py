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

"""Independent metric references from posed simulator visual triangles."""

from itertools import product

import numpy as np

FACE_RMS_M = 0.0015
RING_RMS_M = 0.002

GROUPS = {
    "rigid": (
        "surface_point",
        "visible_region",
        "object_height",
        "height_above_support",
        "supported_height",
    ),
    "box": (
        "rectangle_center",
        "top_size",
        "top_corners",
        "cuboid_corners",
        "plane",
        "plane_normal",
    ),
    "plate": ("plate_center",),
    "can": (
        "lid_center",
        "body_segment_center",
        "axis",
        "body_center",
        "body_radii",
        "radius",
        "rim_center",
        "rim_radius",
        "bottom_center",
        "height",
    ),
    "opening": ("inner_rim_center", "inner_rim_radius", "rim_extrema"),
}


def _face_planes(tri):
    """Area-weighted planes of the six face interiors, excluding bevels."""
    low, high = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
    centers = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normals, axis=1)
    planes = []
    residuals = []
    for axis, side in product(range(3), (0, 1)):
        level = (low, high)[side][axis]
        keep = (abs(centers[:, axis] - level) < 0.12 * (high - low)[axis]) & (
            abs(normals[:, axis]) > 0.94 * area
        )
        if not keep.any():
            raise ValueError("Visual mesh lacks a planar cuboid face")
        pts = tri[keep].reshape(-1, 3)
        weights = np.repeat(area[keep], 3)
        center = np.average(pts, axis=0, weights=weights)
        q = pts - center
        n = np.linalg.eigh((q.T * weights) @ q)[1][:, 0]
        residual = np.sqrt(np.average((q @ n) ** 2, weights=weights))
        if residual > FACE_RMS_M:
            raise ValueError("Visual cuboid face exceeds 1.5 mm RMS nonplanarity")
        planes.append((n, center @ n))
        residuals.append(float(residual))
    corners = []
    for z, x, y in product((1, 0), (0, 1), (0, 1)):
        normals, offsets = zip(planes[x], planes[2 + y], planes[4 + z], strict=True)
        corners.append(np.linalg.solve(normals, offsets))
    return np.array(corners), residuals


def _axis_surface(tri, xy):
    """Highest triangle intersection along the local vertical through xy."""
    a, b, c = tri.transpose(1, 0, 2)
    u, v = b - a, c - a
    d = xy - a[:, :2]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = abs(det) > 1e-14
    det = np.where(valid, det, 1)
    s = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / det
    t = (u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) / det
    inside = valid & (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
    if not inside.any():
        raise ValueError("No material under mesh axis")
    return float((a[:, 2] + s * u[:, 2] + t * v[:, 2])[inside].max())


def _circle(points):
    """Algebraic circle of uniformly spaced meridian landmarks in the axial plane."""
    xy = points[:, :2]
    a, b, k = np.linalg.lstsq(
        np.c_[2 * xy, np.ones(len(xy))], (xy * xy).sum(axis=1), rcond=None
    )[0]
    center = np.array([a, b, points[:, 2].mean()])
    radius = float(np.sqrt(k + a * a + b * b))
    radial = np.linalg.norm(xy - center[:2], axis=1) - radius
    rms = float(np.sqrt(np.mean(radial**2 + (points[:, 2] - center[2])**2)))
    if rms > min(RING_RMS_M, 0.06 * radius):
        raise ValueError(f"Noncircular mesh section: RMS {rms}, radius {radius}")
    return center, radius, rms


def section_radii(sections: list[np.ndarray], heights: np.ndarray) -> np.ndarray:
    """Mean outer radius at each height from exact meridian/triangle intersections."""
    results = []
    for segments in sections:
        h0, r0, h1, r1 = segments.T
        h = np.atleast_1d(heights)[:, None]
        active = (h >= np.minimum(h0, h1)) & (h <= np.maximum(h0, h1)) & (h0 != h1)
        t = (h - h0) / np.where(h0 != h1, h1 - h0, 1)
        results.append(np.max(np.where(active, r0 + t * (r1 - r0), -np.inf), axis=1))
    return np.mean(results, axis=0)


def _meridians(group, tri):
    rim, base, sections = [], [], []
    # Intersect each radial half-plane with actual triangle edges. End landmarks
    # are the extrema of the resulting piecewise linear axial silhouette.
    a = tri.reshape(-1, 3)
    b = np.roll(tri, -1, axis=1).reshape(-1, 3)
    for angle in np.arange(72) * np.pi / 36:
        direction = np.array([np.cos(angle), np.sin(angle)])
        tangent = np.array([-direction[1], direction[0]])
        da, db = a[:, :2] @ tangent, b[:, :2] @ tangent
        crosses = (da > 0) != (db > 0)
        q = (
            a[crosses]
            + (b[crosses] - a[crosses])
            * (da[crosses] / (da[crosses] - db[crosses]))[:, None]
        )
        r = q[:, :2] @ direction
        outer = q[r > (0 if group == "opening" else 0.65 * r.max())]
        if group == "plate":
            rim.append(q[r.argmax()])
            continue
        # On a horizontal lip, take its cavity-side edge. For a can use the
        # outer edge of the top and bottom seam instead.
        crest = outer[abs(outer[:, 2] - outer[:, 2].max()) < 1e-7]
        on_crest = crest[:, :2] @ direction
        rim.append(
            crest[on_crest.argmin() if group == "opening" else on_crest.argmax()]
        )
        if group == "can":
            foot = outer[abs(outer[:, 2] - outer[:, 2].min()) < 1e-7]
            base.append(foot[(foot[:, :2] @ direction).argmax()])
            # Two intersections per crossing triangle form a segment in r/z.
            lines = q.reshape(-1, 2, 3)
            radii = lines[:, :, :2] @ direction
            sections.append(
                np.column_stack(
                    (lines[:, 0, 2], radii[:, 0], lines[:, 1, 2], radii[:, 1])
                )
            )
    return rim, base, sections


def mesh_reference(
    group: str,
    triangles: np.ndarray,
    body_rotation: np.ndarray,
    up: np.ndarray,
    support: float,
) -> dict:
    """Measure the full visual mesh in metres, independently of RGB-D predictions."""
    world = np.asarray(triangles, dtype=float)
    origin = world.mean(axis=(0, 1))
    height = world @ up
    if group == "rigid":
        return {
            "supported_height": float(height.max() - support),
            "mesh_height_m": float(np.ptp(height)),
        }
    # Asset axes preserve the physical faces even after rotation about world up.
    vertical = int(np.argmax(abs(body_rotation.T @ up)))
    z = body_rotation[:, vertical] * np.sign(body_rotation[:, vertical] @ up)
    x = body_rotation[:, (vertical + 1) % 3]
    basis = np.column_stack((x, np.cross(z, x), z))
    tri = (world - origin) @ basis

    def xyz(p):
        return (np.asarray(p) @ basis.T + origin).tolist()

    if group == "box":
        corners, rms = _face_planes(tri)
        roof = corners[:4]
        sizes = [
            np.linalg.norm(roof[j] - roof[i])
            for i, j in ((0, 1), (2, 3), (0, 2), (1, 3))
        ]
        top = xyz(roof.mean(0))
        normal = np.cross(roof[1] - roof[0], roof[2] - roof[0])
        normal = basis @ (normal / np.linalg.norm(normal))
        if normal @ up < 0:
            normal = -normal
        return {
            "rectangle_center": top,
            "top_size": sorted(
                np.mean(np.reshape(sizes, (2, 2)), axis=1).tolist(), reverse=True
            ),
            "top_corners": xyz(roof),
            "cuboid_corners": xyz(corners),
            "plane": {"point": top, "normal": normal.tolist()},
            "plane_normal": normal.tolist(),
            "face_rms_m": rms,
        }

    low, high = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
    mid = (high + low) / 2
    tri[:, :, :2] -= mid[:2]
    origin = origin + basis[:, :2] @ mid[:2]
    lo, hi = low[2], high[2]
    if group == "opening" and hi - _axis_surface(tri, np.zeros(2)) < 0.25 * (hi - lo):
        raise ValueError("Mesh has no open cavity under the lip")
    rim, base, sections = _meridians(group, tri)
    top, radius, rms = _circle(np.array(rim))
    refs = {"ring_rms_m": rms, "meridians": len(rim)}
    if group == "plate":
        if hi - lo > 0.5 * radius:
            raise ValueError("Expected a shallow plate mesh")
        return {**refs, "plate_center": xyz([*top[:2], _axis_surface(tri, top[:2])])}
    if group == "opening":
        return {
            **refs,
            "inner_rim_center": xyz(top),
            "inner_rim_radius": radius,
            "rim_extrema": {"center": xyz(top), "radius": radius, "normal": z.tolist()},
        }
    center_z = _axis_surface(tri, top[:2])
    if group != "can" or abs(center_z - top[2]) > 0.12 * (hi - lo):
        raise ValueError("Expected a sealed, flat-ended cylindrical mesh")
    bottom, _, lower_rms = _circle(np.array(base))
    axis = top - bottom
    length = float(np.linalg.norm(axis))
    levels = lo + (hi - lo) * np.linspace(0.01, 0.99, 99)
    profile = section_radii(sections, levels)
    if not np.isfinite(profile).all():
        raise ValueError("Incomplete mesh barrel sections")
    # The barrel is the connected straight-wall interval containing mid-height.
    middle = len(levels) // 2
    good = abs(profile - profile[middle]) <= max(0.001, 0.03 * profile[middle])
    breaks = np.flatnonzero(~good)
    first = max([0, *(breaks[breaks < middle] + 1)])
    last = min([len(levels) - 1, *(breaks[breaks > middle] - 1)])
    if levels[last] - levels[first] < 0.45 * (hi - lo):
        raise ValueError("Mesh has no continuous cylindrical barrel")
    center = (top + bottom) / 2
    return {
        **refs,
        "lower_ring_rms_m": lower_rms,
        "lid_center": xyz([*top[:2], center_z]),
        "body_segment_center": xyz(
            bottom
            + (top - bottom)
            * ((levels[first] + levels[last]) / 2 - bottom[2])
            / axis[2]
        ),
        "axis": {"point": xyz(center), "direction": (basis @ axis / length).tolist()},
        "body_center": xyz(center),
        "height": length,
        "rim_center": xyz(top),
        "bottom_center": xyz(bottom),
        "rim_radius": radius,
        "radius": radius,
        "body_radii": {
            "origin": xyz([0, 0, 0]),
            "direction": z.tolist(),
            "range_m": [float(levels[0]), float(levels[-1])],
            "sections": sections,
        },
    }
