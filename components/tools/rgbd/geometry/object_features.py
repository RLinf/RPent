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

"""Fit the upper circular rim of a segmented object in one RGB-D observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, find_objects

from components.tools.rgbd.geometry.geometry import (
    FitOptions,
    ShapeFit,
    fit_circle,
    outer_boundary,
)
from components.tools.rgbd.geometry.rgbd_parts import upper_rim_plane
from components.tools.rgbd.observation import GeometryObservation

PLANE_TOLERANCE_M = 0.0019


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


def fit_ring_center(
    obs: GeometryObservation, mask: np.ndarray, options: FitOptions
) -> ShapeFit:
    """Fit the center of the object's fully visible upper rim in its own plane."""
    box = find_objects(mask, max_label=1)[0]
    if box is None:
        return ShapeFit(reason="too_few_valid_object_points")
    roi = tuple(slice(max(0, span.start - 1), span.stop + 1) for span in box)
    material = mask[roi]
    # SAM supplies the object outline even if depth beyond it is missing.
    outline = material & binary_dilation(~binary_fill_holes(material))
    region = _ObjectRegion(
        obs.world_xyz[roi], obs.valid_mask[roi], material, outline, obs
    )
    try:
        return _ring_center(region, options)
    except (np.linalg.LinAlgError, FloatingPointError):
        return ShapeFit(reason="unstable_circle_fit")


def ring_center_result(obs: GeometryObservation, fit: ShapeFit) -> dict[str, Any]:
    """Package the rim measurement and its evidence for the saved artifact."""
    params = fit.parameters
    field = {
        "value": params["center"] if fit.accepted else None,
        "definition": "center_of_visible_upper_rim_in_its_plane",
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


def summarize_ring(data: dict, field: dict) -> None:
    """Report the rim fit and any object-selection warning."""
    warnings = data.get("warnings", []) + [
        {"quantity": "ring_center", "reason": warning}
        for warning in field.get("warnings", ())
    ]
    found = bool(field.get("fit_accepted") and field.get("value") is not None)
    data.update(
        geometry={"ring_center": field},
        found=found,
        warnings=warnings,
        evidence_status="inferred" if found else "unknown",
    )
    if found:
        data["status"] = "warning" if warnings else "usable"
    else:
        data.update(
            status="insufficient_evidence",
            missing_geometry=["ring_center"],
            reason=field.get("reason") or "requested_geometry_incomplete",
        )
