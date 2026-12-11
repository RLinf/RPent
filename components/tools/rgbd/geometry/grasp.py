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

"""Grasp, hollow rim, roofed cavity, and support placement RGB-D geometry."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from .clearance import clear_top_grasp_yaw, palm_inside_mask, query_vertical_access, top_down_palm_overlap
from .common import _RIM_OBSTACLE_TILT_DEG, DEFAULT_GRIPPER, GripperGeometry, estimate_support_height, finite_points


def _foreground_points(points: np.ndarray, support_z: float | None) -> np.ndarray:
    """Filter out planar support-surface bleed below ``support_z + 4 mm``."""
    if support_z is None:
        return points
    fg = points[points[:, 2] >= float(support_z) + 0.004]
    return fg if (len(fg) >= 40 and len(fg) >= 0.25 * len(points)) else points


def _pca_extent_2d(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return minor/major 2D PCA directions and [5%, 95%] spans along each axis."""
    pts_xy = points[:, :2].astype(float)
    _, evecs = np.linalg.eigh(np.cov((pts_xy - pts_xy.mean(axis=0)).T))
    minor_dir, major_dir = evecs[:, 0], evecs[:, 1]
    return (
        minor_dir,
        major_dir,
        float(np.ptp(np.percentile(pts_xy @ minor_dir, [5, 95]))),
        float(np.ptp(np.percentile(pts_xy @ major_dir, [5, 95]))),
    )


def _yaw_along(axis_xy: np.ndarray) -> float:
    """Fold a 2D closing direction into the canonical ``[-pi/2, pi/2)`` wrist yaw."""
    return (float(np.arctan2(axis_xy[1], axis_xy[0])) % np.pi) - np.pi / 2


def _select_rim_contact(
    rim_xy: np.ndarray,
    center: np.ndarray,
    rim_z: float,
    base_z: float,
    approach_xyz: Sequence[float],
    world_map: np.ndarray | None,
    gripper: GripperGeometry,
    rim_obstacle_tilt_deg: float,
) -> tuple[np.ndarray, float, float, list[float] | None]:
    """Choose the clearest radial rim sector and optional away-tilt vector."""
    radial = rim_xy - center
    unit = radial / np.linalg.norm(radial, axis=1, keepdims=True)
    towards = np.asarray(approach_xyz[:2], dtype=float) - center
    towards_unit = towards / max(float(np.linalg.norm(towards)), 1e-6)
    alignment = unit @ towards_unit
    contact = center + np.median(radial[alignment >= np.percentile(alignment, 97)], axis=0)

    cells_xy = np.empty((0, 2), dtype=float)
    if world_map is not None:
        z_low, z_high = rim_z + 0.015, rim_z + 0.015 + gripper.wrist_clearance_height_m
        raised = world_map[np.isfinite(world_map).all(axis=-1) & (world_map[..., 2] >= z_low) & (world_map[..., 2] <= z_high)]
        if len(approach_xyz) >= 3 and float(approach_xyz[2]) > rim_z - 0.035:
            near_eef = np.hypot(raised[:, 0] - float(approach_xyz[0]), raised[:, 1] - float(approach_xyz[1])) <= 0.09
            raised = raised[~(near_eef & (raised[:, 2] > float(approach_xyz[2]) - 0.06))]
        if len(raised):
            cells_xy = np.unique(np.floor(raised[:, :2] / 0.01).astype(int), axis=0) * 0.01 + 0.005

        def rim_palm_cells(cand_raw: np.ndarray) -> int:
            cand_vec = cand_raw - center
            if not len(cells_xy) or float(np.linalg.norm(cand_vec)) < 1e-6:
                return 0
            return top_down_palm_overlap(cells_xy - (center + cand_vec * 0.82), _yaw_along(cand_vec), gripper)

        if rim_palm_cells(contact) >= 2:
            sector_idx = np.floor(((np.arctan2(unit[:, 1], unit[:, 0]) + np.pi) % (2 * np.pi)) / (np.pi / 12)).astype(int)
            best_choice: tuple[tuple[int, float], np.ndarray] | None = None
            for sec in range(24):
                mask_sec = sector_idx == sec
                if int(np.count_nonzero(mask_sec)) < 3:
                    continue
                cand_raw = center + np.median(radial[mask_sec], axis=0)
                if (cand_norm := float(np.linalg.norm(cand_raw - center))) < 1e-6:
                    continue
                score = (rim_palm_cells(cand_raw), -float(((cand_raw - center) / cand_norm) @ towards_unit))
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, cand_raw)
            if best_choice is not None:
                contact = best_choice[1]

    yaw = _yaw_along(contact - center)
    contact = center + (contact - center) * 0.82
    tilt_away_xy = None
    grasp_z = max(base_z + 0.012, rim_z - 0.015)
    if world_map is not None and len(cells_xy):
        inside = palm_inside_mask(cells_xy - contact, yaw, gripper)
        if inside.any():
            away = contact - np.median(cells_xy[inside], axis=0)
            if (away_norm := float(np.linalg.norm(away))) > 1e-4:
                away_unit = away / away_norm
                jaw_axis = np.array([-np.sin(yaw), np.cos(yaw)])
                tilt_away_xy = away_unit.round(4).tolist()
                jaw_z_lift = 0.5 * gripper.gripper_max_open_m * float(np.sin(np.deg2rad(rim_obstacle_tilt_deg))) * abs(float(jaw_axis @ away_unit))
                grasp_z = max(base_z + 0.006 + jaw_z_lift, rim_z - 0.015 - jaw_z_lift)
    return contact, yaw, grasp_z, tilt_away_xy


def measure_rim_or_support(
    points: np.ndarray,
    measure: str,
    support_z: float | None,
    approach_xyz: Sequence[float] | None,
    *,
    world_map: np.ndarray | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    rim_obstacle_tilt_deg: float = _RIM_OBSTACLE_TILT_DEG,
) -> dict[str, Any]:
    """Measure either a flat support surface or a collision-checked rim grasp."""
    active_points = points if measure == "support_surface" else _foreground_points(points, support_z)
    bounds = np.percentile(active_points[:, :2], [3, 97], axis=0)
    center, span = bounds.mean(axis=0), bounds[1] - bounds[0]
    if np.any(span < 0.035) or np.any(span > 0.45):
        return {"error": "Expected a visible rim or support with measurable width"}
    distance = np.linalg.norm((active_points[:, :2] - center) / span, axis=1)
    interior = active_points[distance < 0.22]
    wide_body = measure == "adaptive_grasp" and approach_xyz is not None and float(min(span)) > gripper.gripper_max_open_m * 0.90
    if len(interior) < 20 and not wide_body:
        return {"error": "Interior depth is occluded or too sparse"}
    if measure == "support_surface":
        if np.ptp(np.percentile(interior[:, 2], [20, 80])) > 0.012:
            return {"error": "Destination does not have a flat central support"}
        return {"xyz": [*center.tolist(), float(np.median(interior[:, 2]))], "span_xy_m": span.tolist()}

    rim_z = float(np.percentile(active_points[:, 2], 97))
    interior_z = float(np.median(interior[:, 2])) if len(interior) else float(np.percentile(active_points[:, 2], 15))
    base_z = float(support_z) if support_z is not None else float(min(interior_z, np.percentile(active_points[:, 2], 5)))
    if approach_xyz is None:
        return {"error": "No supported hollow rim with visible inside depth"}
    is_hollow = (
        rim_z - base_z >= 0.008 and ((len(interior) >= 20 and rim_z - interior_z >= 0.004) or (wide_body and len(interior) <= 5 and rim_z - base_z >= 0.025))
        if wide_body
        else (len(interior) >= 20 and rim_z - base_z >= 0.018 and rim_z - interior_z >= 0.012)
    )
    if not is_hollow:
        return {"error": "No supported hollow rim with visible inside depth"}

    rim = active_points[(active_points[:, 2] >= rim_z - (0.012 if (wide_body and len(interior) <= 5) else 0.010)) & (distance > 0.30)]
    if len(rim) < 20:
        return {"error": "Too few visible points on the rim"}

    minor_dir, major_dir, minor_span, major_span = _pca_extent_2d(rim)
    if minor_span < gripper.gripper_max_open_m * 0.65 and major_span >= max(0.045, 2.0 * minor_span):
        rim_xy = rim[:, :2].astype(float)
        rim_med, body_center = np.median(rim_xy, axis=0), np.median(active_points[:, :2].astype(float), axis=0)
        if float((body_center - rim_med) @ major_dir) < 0:
            major_dir = -major_dir
        proj = (rim_xy - rim_med) @ major_dir
        band = rim_xy[np.abs(proj - float(np.percentile(proj, 70))) <= 0.015]
        contact = np.median(band, axis=0) if len(band) >= 5 else rim_med
        return {
            "xyz": [*contact.tolist(), max(base_z + 0.015, rim_z - 0.015)],
            "center_xy": body_center.tolist(),
            "span_xy_m": span.tolist(),
            "support_z": base_z,
            "yaw": _yaw_along(minor_dir),
        }

    contact, yaw, grasp_z, tilt_away_xy = _select_rim_contact(
        rim[:, :2].astype(float), center, rim_z, base_z, approach_xyz, world_map, gripper, rim_obstacle_tilt_deg
    )
    return {
        "xyz": [*contact.tolist(), grasp_z],
        "center_xy": center.tolist(),
        "span_xy_m": span.tolist(),
        "support_z": base_z,
        "yaw": yaw,
        **({"tilt_away_xy": tilt_away_xy} if tilt_away_xy is not None else {}),
    }


def _measure_roofed_cavity(points: np.ndarray, gripper: GripperGeometry) -> dict[str, Any] | None:
    """Detect a roofed side-opening cavity via 3D vertical occupancy and return an interior pose."""
    if len(points) < 40:
        return None
    top_z = float(np.percentile(points[:, 2], 95))
    lower = points[points[:, 2] <= top_z - gripper.finger_length_m]
    if len(lower) < 20:
        return None
    floor_band = lower[lower[:, 2] <= float(np.percentile(lower[:, 2], 45))]
    if len(floor_band) < 15:
        floor_band = lower
    _, _, minor_span, major_span = _pca_extent_2d(floor_band)
    if minor_span < 0.025 or major_span > 0.50:
        return None
    floor_xy, floor_z = np.median(floor_band[:, :2], axis=0), float(np.percentile(floor_band[:, 2], 20))
    has_roof, ceiling_z = query_vertical_access(points, floor_xy, floor_z, gripper=gripper)
    if not has_roof or ceiling_z is None:
        return None
    xy_bounds = np.percentile(floor_band[:, :2], [10, 90], axis=0)
    z = max(floor_z + 0.015, min(floor_z + 0.035, ceiling_z - 0.030))
    return {
        "xyz": [round(float(floor_xy[0]), 4), round(float(floor_xy[1]), 4), round(float(z), 4)],
        "span_xy_m": (xy_bounds[1] - xy_bounds[0]).round(4).tolist(),
        "roofed_cavity": True,
        "ceiling_z": round(float(ceiling_z), 4),
    }


def _fit_antipodal_top_grasp(points: np.ndarray, support_z: float | None, gripper: GripperGeometry) -> dict[str, Any]:
    """Compute a gripper-width-feasible antipodal grasp on an object surface or vertical face."""
    fg = _foreground_points(points, support_z)
    z_span = float(np.ptp(np.percentile(fg[:, 2], [5, 95]))) if len(fg) >= 10 else 0.0
    top_z = float(np.percentile(fg[:, 2], 95))
    surface = fg[fg[:, 2] >= top_z - 0.015]
    if z_span >= 0.025 and (len(surface) < 20 or _pca_extent_2d(surface)[2] < 0.008):
        deeper = fg[fg[:, 2] >= top_z - gripper.finger_length_m]
        if len(deeper) >= 20:
            surface = deeper
    if len(surface) < 20:
        return {"error": "Too few valid surface pixels"}

    minor_dir, major_dir, minor_span, major_span = _pca_extent_2d(surface)
    xy_bounds = np.percentile(surface[:, :2], [5, 95], axis=0)
    spans, xy = xy_bounds[1] - xy_bounds[0], xy_bounds.mean(axis=0)
    z = max(top_z - 0.025, (support_z + top_z) / 2) if (support_z is not None and support_z < top_z) else top_z - 0.025

    yaw_out: dict[str, float] = {}
    max_minor = max(0.10, gripper.gripper_max_open_m * 1.25)
    if minor_span < 0.008 and z_span >= gripper.finger_length_m * 0.65 and 0.015 <= major_span <= gripper.gripper_max_open_m * 0.85:
        yaw_out["yaw"] = round(_yaw_along(major_dir), 4)
    elif 0.008 <= minor_span <= max_minor and 0.008 <= major_span <= 0.35:
        if (support_z is None or top_z - support_z > 0.035) and minor_span < gripper.gripper_max_open_m * 0.80 and major_span >= max(0.035, 1.4 * minor_span):
            yaw_out["yaw"] = round(_yaw_along(minor_dir), 4)
    else:
        return {"error": "Surface dimensions are outside the expected range", "span_xy_m": spans.round(4).tolist()}
    return {"xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z), 4)], "span_xy_m": spans.round(4).tolist(), "support_z": support_z, **yaw_out}


def measure_transfer_pose(
    points: np.ndarray,
    measure: Literal["top_grasp", "container_opening", "adaptive_grasp", "support_surface"],
    *,
    support_z: float | None = None,
    approach_xyz: Sequence[float] | None = None,
    world_map: np.ndarray | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    rim_obstacle_tilt_deg: float = _RIM_OBSTACLE_TILT_DEG,
) -> dict[str, Any]:
    """Compute a grasp, rim-hold, container-opening, or flat-support pose."""
    if measure == "support_surface":
        return measure_rim_or_support(points, measure, support_z, approach_xyz, world_map=world_map, gripper=gripper, rim_obstacle_tilt_deg=rim_obstacle_tilt_deg)
    if measure == "adaptive_grasp":
        top = _fit_antipodal_top_grasp(points, support_z, gripper)
        if "xyz" in top and "yaw" in top:
            return top
        rim = measure_rim_or_support(points, measure, support_z, approach_xyz, world_map=world_map, gripper=gripper, rim_obstacle_tilt_deg=rim_obstacle_tilt_deg)
        return rim if "xyz" in rim else top
    if measure == "top_grasp":
        return _fit_antipodal_top_grasp(points, support_z, gripper)

    roofed = _measure_roofed_cavity(points, gripper)
    if roofed is not None:
        return roofed
    rim_band_z, rim_z = np.percentile(points[:, 2], [70, 95])
    surface = points[points[:, 2] >= rim_band_z]
    if len(surface) < 20:
        return {"error": "Too few valid surface pixels"}
    xy_bounds = np.percentile(surface[:, :2], [5, 95], axis=0)
    spans = xy_bounds[1] - xy_bounds[0]
    if np.any(spans < 0.04) or np.any(spans > 0.50):
        return {"error": "Surface dimensions are outside the expected range", "span_xy_m": spans.round(4).tolist()}
    xy = xy_bounds.mean(axis=0)
    return {"xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(rim_z + 0.035), 4)], "span_xy_m": spans.round(4).tolist()}


def measure_mask_world(
    mask: np.ndarray,
    world_map: np.ndarray,
    min_valid: int = 10,
    *,
    measure: Literal["top_grasp", "container_opening", "adaptive_grasp", "support_surface"] | None = None,
    approach_xyz: Sequence[float] | None = None,
    approach_quat: Sequence[float] | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    rim_obstacle_tilt_deg: float = _RIM_OBSTACLE_TILT_DEG,
) -> dict[str, Any]:
    """Project a 2D segmentation mask to world coordinates and optional grasp measurement."""
    if world_map.ndim != 3 or world_map.shape[2] < 3:
        return {"world_xyz": None, "world_error": f"invalid world map shape: {tuple(world_map.shape)}", "n_pixels": int(mask.sum()), "n_valid": 0, "mask_resized_to_world_shape": False}
    if mask.shape != world_map.shape[:2]:
        return {"world_xyz": None, "world_error": f"mask/world shape mismatch: mask={tuple(mask.shape)}, world={tuple(world_map.shape[:2])}", "n_pixels": int(mask.sum()), "n_valid": 0, "mask_resized_to_world_shape": False}
    ys, xs = np.where(mask)
    if ys.size == 0:
        return {"world_xyz": None, "world_error": "empty mask"}
    pts = finite_points(world_map[ys, xs])
    result: dict[str, Any] = {
        "centroid_pixel": [int(round(float(np.median(xs)))), int(round(float(np.median(ys))))],
        "n_pixels": int(mask.sum()),
        "n_valid": int(pts.shape[0]),
        "mask_resized_to_world_shape": False,
    }
    if pts.shape[0] < min_valid:
        result.update({"world_xyz": None, "world_error": f"too few valid depth pixels ({int(pts.shape[0])})"})
        return result
    result["world_xyz"] = [round(float(np.median(pts[:, i])), 4) for i in range(3)]
    if measure is not None:
        support_z = estimate_support_height(mask, world_map, ys, xs, float(np.percentile(pts[:, 2], 95))) if measure in ("top_grasp", "adaptive_grasp") else None
        measurement = measure_transfer_pose(
            pts[:, :3], measure, support_z=support_z, approach_xyz=approach_xyz, world_map=world_map, gripper=gripper, rim_obstacle_tilt_deg=rim_obstacle_tilt_deg
        )
        if measure == "adaptive_grasp" and approach_quat is not None and support_z is not None and "xyz" in measurement and "yaw" not in measurement and np.percentile(pts[:, 2], 95) - support_z <= 0.035:
            if (yaw := clear_top_grasp_yaw(mask, world_map, pts, measurement["xyz"], approach_quat, gripper=gripper)) is not None:
                measurement["yaw"] = yaw
        result["measurement"] = measurement
    return result
