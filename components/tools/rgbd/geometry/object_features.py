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

"""Fit geometric centers on a specified feature of a segmented object."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Literal, get_args

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label

from components.tools.rgbd.geometry.depth_foreground import local_depth_range
from components.tools.rgbd.geometry.geometry import (
    FitOptions,
    ShapeFit,
    fit_circle,
    outer_boundary,
)
from components.tools.rgbd.geometry.measured_rectangle import (
    observed_face,
    refit_missing_side,
)
from components.tools.rgbd.geometry.rgbd_parts import face_candidates, rim
from components.tools.rgbd.geometry.supported_base import fit_supported_base
from components.tools.rgbd.observation import GeometryObservation

RingFeature = Literal["upper_inner_ring", "upper_outer_ring"]
GeometryFeature = Literal[RingFeature, "upper_face", "supported_round_base"]
GeometryQuantity = Literal[
    "ring_center", "disk_center", "rectangle_center", "base_center"
]
QUANTITIES = get_args(GeometryQuantity)
RING_FEATURES = get_args(RingFeature)
FEATURES_BY_QUANTITY = {
    "ring_center": RING_FEATURES,
    "disk_center": ("upper_face",),
    "rectangle_center": ("upper_face",),
    "base_center": ("supported_round_base",),
}

CENTER_DEFINITIONS = {
    "ring_center": "center_of_selected_observed_circular_boundary",
    "disk_center": "center_of_selected_observed_circular_planar_surface",
    "rectangle_center": "center_of_selected_observed_rectangular_planar_surface",
    "base_center": "intersection_of_rotational_symmetry_axis_and_observed_support_plane",
}


def _circle_on_plane(world, edge, origin, normal, options):
    """Fit observed boundary samples in the selected plane, with its upward normal."""
    points = world[edge]
    if len(points) > options.max_points:
        points = points[np.linspace(0, len(points) - 1, options.max_points, dtype=int)]
    offsets = (points - origin) @ normal
    fit = fit_circle(points - np.outer(offsets, normal), options)
    if fit.parameters:
        fit.parameters["normal"] = normal.tolist()
        fit.quality["radius"] = fit.parameters["radius"]
    return fit


def _ring_center(world, valid, mask, cloud, up, feature, options):
    outer = feature == "upper_outer_ring"
    if outer:
        silhouette = outer_boundary(mask, valid)
        points = world[silhouette]
    else:
        points = cloud
    seed = rim(points, up, outer=outer) if len(points) >= 7 else None
    if seed is None:
        return ShapeFit(reason="circular_boundary_not_resolved")
    origin, normal, radius = seed
    delta = world - origin
    height = delta @ normal
    band = options.distance_threshold_m
    on_plane = mask & valid & (abs(height) <= band)
    if outer:
        if np.quantile(height[mask & valid], 0.99) > 2 * band:
            return ShapeFit(reason="upper_ring_not_observed")
        edge = on_plane & silhouette
    else:
        # An inner edge borders a measured drop inside the opening. Missing
        # depth inside a flat disk supplies no evidence of a hole.
        radial_sq = np.einsum("ijk,ijk->ij", delta, delta) - height**2
        inside = valid & (height < -band) & (radial_sq < radius**2)
        edge = on_plane & binary_dilation(inside)
        if not edge.any():
            return ShapeFit(reason="inner_ring_not_observed")
    fit = _circle_on_plane(world, edge, origin, normal, options)
    if fit.parameters and fit.quality["angular_coverage_deg"] < 235:
        fit.warn("partial_circular_arc")
    return fit


def _disk_center(world, valid, mask, face, options):
    origin, normal, support = face
    on_face = (
        mask & valid & (abs((world - origin) @ normal) <= options.distance_threshold_m)
    )
    # The cleaned cloud selects the plane. Its eroded perimeter would shrink
    # the radius, so measure the boundary on the original depth raster.
    edge = outer_boundary(on_face, valid)
    fit = _circle_on_plane(world, edge, origin, normal, options)
    if fit.parameters:
        radius = fit.parameters["radius"]
        offset = support - fit.parameters["center"]
        radial_sq = np.einsum("ij,ij->i", offset, offset) - (offset @ normal) ** 2
        central = int((radial_sq < (0.5 * radius) ** 2).sum())
        fit.quality.update(surface_samples=len(support), central_face_support=central)
        if central < max(options.min_points // 3, len(support) / 8):
            fit.warn("disk_interior_not_observed")
    return fit


def _rectangle_center(obs, mask, plane):
    face = observed_face(obs, mask, object_mask=mask, plane=plane)
    if face is None:
        return ShapeFit(reason="rectangle_edges_not_observed")
    if face["clipped"] and not face["supported"].all():
        return ShapeFit(
            reason="rectangle_face_at_image_border",
            quality={
                "image_borders": face["image_borders"],
                "physical_edges": face["supported"].tolist(),
            },
        )
    if face["supported"].sum() == 3:
        face = refit_missing_side(obs, mask, plane, face)
    if not face["supported"].all():
        return ShapeFit(reason="rectangle_edges_not_observed")
    return ShapeFit(
        accepted=True,
        parameters={
            "center": face["center"].tolist(),
            "side_lengths_m": sorted(face["sizes"].tolist(), reverse=True),
            "normal": plane[1].tolist(),
        },
        quality={
            "physical_edges": face["supported"].tolist(),
            "support_pixels": face["n_support"],
            "sample_pitch_m": face["pitch"],
            "adjacent_edge_samples": face["adjacent_edge_samples"],
            **({"image_borders": face["image_borders"]} if face["clipped"] else {}),
        },
    )


def _refine_shallow_disk(world, valid, mask, fit, options):
    """Locate an accepted face on its connected circular rim and measured central surface."""
    if any(edge.any() for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1])):
        return
    radius = fit.parameters["radius"]
    center = np.asarray(fit.parameters["center"])
    normal = np.asarray(fit.parameters["normal"])
    band = options.distance_threshold_m
    material = mask & valid
    height = (world - center) @ normal
    low, high = np.quantile(height[material], [0.01, 0.99])
    if high - low > radius / 4:
        return
    edge = outer_boundary(mask, valid)
    rim = _circle_on_plane(world, edge, center, normal, options)
    if (
        not rim.accepted
        or rim.quality["angular_coverage_deg"] < 330
        or rim.quality["inlier_ratio"] < 0.90
    ):
        return
    rim_center = np.asarray(rim.parameters["center"])
    rim_radius = rim.parameters["radius"]
    shift = np.linalg.norm(rim_center - center)
    if not (
        radius + max(shift, band) <= rim_radius <= 1.5 * radius and shift <= 2 * band
    ):
        return
    delta = world - rim_center
    central = material & (
        np.einsum("ijk,ijk->ij", delta, delta) - height**2 < (rim_radius / 2) ** 2
    )
    # A separate platform can have a concentric outline. Trace measured depth
    # across the face so a step or an occluder cannot supply the outer rim.
    smooth = material & (local_depth_range(height, material) <= band)
    components, _ = label(smooth)
    seeds = components[central & smooth & (abs(height) <= band)]
    if len(seeds) < options.min_points:
        return
    connected = components == np.bincount(seeds).argmax()
    middle = connected & central
    perimeter_share = float(binary_dilation(connected)[edge].mean())
    if middle.sum() < 0.9 * central.sum() or perimeter_share < 0.9:
        return
    rise = float(np.median(height[middle]))
    if abs(rise) > band:
        return
    fit.parameters["center"] = (rim_center + rise * normal).tolist()
    fit.quality.update(
        center_source="connected_shallow_rim",
        original_face_center=center.tolist(),
        outer_center_on_plane=rim_center.tolist(),
        outer_radius_m=rim_radius,
        central_height_adjustment_m=rise,
        central_depth_pixels=int(middle.sum()),
        connected_perimeter_fraction=perimeter_share,
    )


def fit_features(
    names: list[GeometryQuantity],
    feature: GeometryFeature | Literal["largest_face"],
    obs: GeometryObservation,
    mask: np.ndarray,
    cloud: np.ndarray,
    options: FitOptions,
    cancel: Callable[[], None],
) -> Iterator[tuple[GeometryQuantity, ShapeFit]]:
    """Fit the requested shapes. Area-based face selection is internal to the fitter."""
    if len(cloud) < 25:
        for name in names:
            yield name, ShapeFit(reason="too_few_valid_object_points")
        return
    if feature == "supported_round_base":
        cancel()
        yield "base_center", fit_supported_base(obs, mask, cloud, options)
        return
    # Keep a one-pixel halo for measured neighbors at the mask boundary.
    box = find_objects(mask, max_label=1)[0]
    roi = tuple(slice(max(0, span.start - 1), span.stop + 1) for span in box)
    world, valid, region = obs.world_xyz[roi], obs.valid_mask[roi], mask[roi]
    up = obs.up_direction
    if feature in RING_FEATURES:
        yield (
            "ring_center",
            _ring_center(world, valid, region, cloud, up, feature, options),
        )
        return

    faces = face_candidates(cloud, up, feature=feature)
    for name in names:
        best = None
        largest_area = 0.0
        for face in faces:
            cancel()
            if name == "disk_center":
                fit = _disk_center(world, valid, region, face, options)
            else:
                fit = _rectangle_center(obs, mask, face[:2])
            if fit.accepted:
                if feature != "largest_face":
                    best = fit
                    break
                params = fit.parameters
                area = (
                    np.pi * params["radius"] ** 2
                    if name == "disk_center"
                    else np.prod(params["side_lengths_m"])
                )
                if area > largest_area:
                    best, largest_area = fit, area
            elif best is None or (not best.parameters and fit.parameters):
                best = fit
        # Preserve which plane won, as well as the fitted dimensions of that face.
        if name == "disk_center" and best is not None and best.accepted:
            _refine_shallow_disk(world, valid, region, best, options)
        yield name, best or ShapeFit(reason="selected_face_not_observed")


def feature_result(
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
        if "normal" in params:
            field["normal_world"] = params["normal"]
        if "radius" in params:
            field["radius_m"] = params["radius"]
        elif "side_lengths_m" in params:
            field["side_lengths_m"] = params["side_lengths_m"]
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
