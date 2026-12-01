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

"""Measure circular rims and disk faces in a segmented RGB-D observation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, get_args

import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, find_objects

from components.tools.rgbd.geometry.geometry import (
    FitOptions,
    ShapeFit,
    fit_circle,
    outer_boundary,
)
from components.tools.rgbd.geometry.rgbd_parts import (
    PLANE_TOLERANCE_M,
    face_candidates,
    object_points,
    upper_rim_plane,
)
from components.tools.rgbd.observation import GeometryObservation

GeometryQuantity = Literal["ring_center", "disk_center"]
QUANTITIES = get_args(GeometryQuantity)

CENTER_DEFINITIONS = {
    "ring_center": "center_of_visible_upper_rim_in_its_plane",
    "disk_center": "center_of_selected_observed_circular_planar_surface",
}


@dataclass(frozen=True)
class _ObjectRegion:
    """Aligned RGB-D samples and the whole-object outline in one cropped view."""

    world: np.ndarray
    valid: np.ndarray
    mask: np.ndarray
    outline: np.ndarray
    observation: GeometryObservation

    def circle_on_plane(self, origin, normal, options: FitOptions) -> ShapeFit:
        height = (self.world - origin) @ normal
        tolerance = min(PLANE_TOLERANCE_M, options.distance_threshold_m)
        on_plane = self.mask & self.valid & (abs(height) <= tolerance)
        edge = outer_boundary(on_plane, self.valid) | (on_plane & self.outline)
        points = self.world[edge]
        if len(points) > options.max_points:
            points = points[
                np.linspace(0, len(points) - 1, options.max_points, dtype=int)
            ]
        offsets = (points - origin) @ normal
        fit = fit_circle(points - np.outer(offsets, normal), options)
        if not fit.parameters:
            return fit

        fit.parameters["normal"] = normal.tolist()
        radius = fit.parameters["radius"]
        fit.quality["radius"] = radius
        # Only actual image borders can touch the mask inside the padded crop.
        border = np.zeros_like(on_plane)
        border[[0, -1], :] = border[:, [0, -1]] = True
        if np.any(self.mask & border):
            center = np.asarray(fit.parameters["center"])
            distances = np.linalg.norm(self.world[on_plane & border] - center, axis=1)
            clipped = np.any(distances <= radius + options.distance_threshold_m)
            if np.any(self.mask & border & ~self.valid):
                # A depth gap at the image edge may belong to the rim or to a handle.
                clipped |= not self._circle_inside_image(center, normal, radius)
            if clipped:
                fit.warn("circular_boundary_at_image_border")
        return fit

    def _circle_inside_image(self, center, normal, radius) -> bool:
        obs = self.observation
        if obs.intrinsics is None:
            return False
        height, width = obs.valid_mask.shape
        x, y, z = obs.intrinsics
        inward = np.stack((x, (width - 1) * z - x, y, (height - 1) * z - y))
        rotation = obs.camera_to_world[:3, :3]
        center_camera = (center - obs.camera_to_world[:3, 3]) @ rotation
        normal_camera = normal @ rotation
        # The full circle must clear each image-edge plane. Its extent toward
        # that plane is the radius times the length of the in-plane direction.
        extent = radius * np.linalg.norm(np.cross(inward, normal_camera), axis=1)
        return bool(np.all(inward @ center_camera > extent))


def _ring_center(region: _ObjectRegion, options: FitOptions) -> ShapeFit:
    points = region.world[region.mask & region.valid]
    if len(points) < options.min_points:
        return ShapeFit(reason="too_few_valid_object_points")
    plane = upper_rim_plane(points, region.observation.up_direction)
    if plane is None:
        return ShapeFit(reason="circular_boundary_not_resolved")
    origin, normal = plane
    if np.quantile((points - origin) @ normal, 0.99) > 2 * options.distance_threshold_m:
        return ShapeFit(reason="upper_ring_not_observed")
    return region.circle_on_plane(origin, normal, options)


def _disk_center(
    region: _ObjectRegion, options: FitOptions, cancel: Callable[[], None]
) -> ShapeFit:
    obs = region.observation
    cloud = object_points(
        region.world, region.valid, region.mask, obs.camera_to_world[:3, 2]
    )
    if len(cloud) < 25:
        return ShapeFit(reason="too_few_valid_object_points")
    rejected = None
    for origin, normal, support in face_candidates(cloud, obs.up_direction):
        cancel()
        fit = region.circle_on_plane(origin, normal, options)
        if fit.parameters:
            center = np.asarray(fit.parameters["center"])
            offset = support - center
            heights = offset @ normal
            radial_sq = np.einsum("ij,ij->i", offset, offset) - heights**2
            central = radial_sq < (0.5 * fit.parameters["radius"]) ** 2
            count = int(central.sum())
            fit.quality.update(surface_samples=len(support), central_face_support=count)
            if count < max(options.min_points // 3, len(support) / 8):
                fit.warn("disk_interior_not_observed")
            elif fit.accepted:
                # The center belongs at the measured surface height of this face.
                fit.parameters["center"] = (
                    center + np.median(heights[central]) * normal
                ).tolist()
                return fit
        if rejected is None or (not rejected.parameters and fit.parameters):
            rejected = fit
    return rejected or ShapeFit(reason="selected_face_not_observed")


def fit_centers(
    names: list[GeometryQuantity],
    obs: GeometryObservation,
    mask: np.ndarray,
    options: FitOptions,
    cancel: Callable[[], None],
) -> Iterator[tuple[GeometryQuantity, ShapeFit]]:
    """Measure each requested center independently on the same pinned mask."""
    box = find_objects(mask, max_label=1)[0]
    roi = tuple(slice(max(0, span.start - 1), span.stop + 1) for span in box)
    material = mask[roi]
    # SAM supplies the object outline even if depth beyond it is missing.
    outline = material & binary_dilation(~binary_fill_holes(material))
    region = _ObjectRegion(
        obs.world_xyz[roi], obs.valid_mask[roi], material, outline, obs
    )
    for name in names:
        cancel()
        try:
            if name == "ring_center":
                fit = _ring_center(region, options)
            else:
                fit = _disk_center(region, options, cancel)
        except (np.linalg.LinAlgError, FloatingPointError):
            fit = ShapeFit(reason="unstable_circle_fit")
        yield name, fit


def center_result(
    name: GeometryQuantity, obs: GeometryObservation, fit: ShapeFit
) -> dict[str, Any]:
    """Package the center and dimensions from one fit with their shared evidence."""
    params = fit.parameters
    field = {
        "value": params["center"] if fit.accepted else None,
        "definition": CENTER_DEFINITIONS[name],
        "unit": "m",
        "source_step": obs.step,
        "source_camera": obs.camera,
        "world_frame_id": obs.world_frame_id,
        "source_refs": dict(obs.source_refs),
        "evidence_status": "inferred" if fit.accepted else "unknown",
        "fit_accepted": fit.accepted,
        "warnings": fit.warnings,
        "quality": fit.quality,
        "reason": fit.reason,
    }
    if fit.accepted:
        field.update(normal_world=params["normal"], radius_m=params["radius"])
    elif params:
        field["quality"] = {**fit.quality, "candidate_parameters": params}
    return field


def summarize_fits(data: dict, fields: dict) -> None:
    """Report the requested fits and their object-selection warnings."""
    object_warnings = data.get("warnings", [])
    warnings = object_warnings + [
        {"quantity": name, "reason": warning}
        for name, field in fields.items()
        for warning in field.get("warnings", ())
    ]
    missing = [
        name
        for name, field in fields.items()
        if not field.get("fit_accepted") or field.get("value") is None
    ]
    found = len(missing) < len(fields)
    if not found:
        status = "insufficient_evidence"
    elif missing:
        status = "partial"
    elif warnings:
        status = "warning"
    else:
        status = "usable"
    data.update(
        geometry=fields,
        found=found,
        status=status,
        warnings=warnings,
        evidence_status="inferred" if found else "unknown",
    )
    if missing:
        data["missing_geometry"] = missing
        data["reason"] = next(
            (fields[name]["reason"] for name in missing if fields[name].get("reason")),
            "requested_geometry_incomplete",
        )
