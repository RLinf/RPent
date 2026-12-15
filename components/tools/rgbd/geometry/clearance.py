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

"""Gripper palm and travel-corridor clearance geometry helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .common import DEFAULT_GRIPPER, GripperGeometry


def palm_inside_mask(
    relative_xy: np.ndarray, yaw: float, gripper: GripperGeometry = DEFAULT_GRIPPER
) -> np.ndarray:
    """Return a boolean mask of points inside the oriented top-down palm box."""
    palm_x = np.array([np.cos(yaw), np.sin(yaw)])
    jaw_axis = np.array([-palm_x[1], palm_x[0]])
    return (np.abs(relative_xy @ palm_x) < gripper.palm_half_x_m) & (
        np.abs(relative_xy @ jaw_axis) < gripper.palm_half_y_m
    )


def top_down_palm_overlap(
    relative_xy: np.ndarray, yaw: float, gripper: GripperGeometry = DEFAULT_GRIPPER
) -> int:
    """Count raised scene samples inside the gripper palm footprint."""
    return int(np.count_nonzero(palm_inside_mask(relative_xy, yaw, gripper)))


def _corridor_samples(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    exclude_mask: np.ndarray | None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    stride = max(1, min(world.shape[:2]) // 256)
    sub_world = world[::stride, ::stride, :3]
    valid = np.isfinite(sub_world).all(axis=2) & (np.abs(sub_world).sum(axis=2) > 0)
    if exclude_mask is not None:
        valid &= ~exclude_mask[::stride, ::stride]
    if z_floor is not None:
        valid &= sub_world[..., 2] > z_floor
    if z_ceil is not None:
        valid &= sub_world[..., 2] < z_ceil
    pts_list = [np.asarray(wp, dtype=np.float64) for wp in waypoints]
    expanded: list[np.ndarray] = []
    for idx, wp in enumerate(pts_list):
        expanded.append(wp)
        if idx + 1 < len(pts_list):
            expanded.append(0.5 * (wp + pts_list[idx + 1]))
    return sub_world[valid], expanded


def _overlap_for_yaw(
    scene_pts: np.ndarray,
    expanded: list[np.ndarray],
    yaw: float,
    z_floor: float | None,
    *,
    cell_m: float | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> int:
    if not scene_pts.size:
        return 0
    total, box_half = 0, gripper.palm_half_width_m * 2.0
    for wp in expanded:
        rel = scene_pts - wp
        wp_floor = float(wp[2]) + gripper.palm_clearance_z_m
        if z_floor is not None:
            wp_floor = max(z_floor, wp_floor)
        near = (np.abs(rel[:, :2]).max(axis=1) < box_half) & (scene_pts[:, 2] > wp_floor)
        raised = rel[near, :2]
        if not raised.size:
            continue
        if cell_m is None:
            total += top_down_palm_overlap(raised, yaw, gripper)
        else:
            inside = palm_inside_mask(raised, yaw, gripper)
            if inside.any():
                total += int(len(np.unique(np.floor(scene_pts[near][inside, :2] / cell_m).astype(int), axis=0)))
    return int(total)


def corridor_palm_overlap(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> int:
    """Count raised obstacle points inside the palm along a waypoint corridor."""
    scene_pts, expanded = _corridor_samples(world, waypoints, exclude_mask, z_floor, z_ceil)
    return _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, gripper=gripper)


def corridor_obstacle_cells(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    yaw: float,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float = 0.01,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> int:
    """Count resolution-independent occupied XY cells inside the palm along waypoints."""
    scene_pts, expanded = _corridor_samples(world, waypoints, exclude_mask, z_floor, z_ceil)
    return _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, cell_m=cell_m, gripper=gripper)


def _valid_points(
    points_or_world: np.ndarray,
    *,
    exclude_xy: Sequence[float] | None = None,
    exclude_radius_m: float = 0.10,
    stride: int = 1,
) -> np.ndarray:
    """Extract finite non-zero 3D points, optionally subsampled and robot-column masked."""
    arr = points_or_world[::stride, ::stride, :3].reshape(-1, 3) if points_or_world.ndim == 3 else points_or_world.reshape(-1, 3)
    pts = arr[np.isfinite(arr).all(axis=1) & (np.abs(arr).sum(axis=1) > 0)].astype(np.float64)
    if exclude_xy is not None and pts.size:
        pts = pts[np.linalg.norm(pts[:, :2] - np.asarray(exclude_xy[:2], dtype=np.float64), axis=1) >= exclude_radius_m]
    return pts


def _occupied_xy_cells(xy: np.ndarray, cell_m: float) -> np.ndarray:
    """Quantize 2D points into unique ``cell_m`` occupancy cell centers."""
    if not xy.size:
        return np.empty((0, 2), dtype=float)
    return np.unique(np.floor(xy / cell_m).astype(int), axis=0) * cell_m + 0.5 * cell_m


def overhead_obstacle_cells(
    world: np.ndarray,
    xy: Sequence[float],
    z_low: float,
    z_high: float,
    radius_m: float,
    *,
    cell_m: float = 0.01,
    exclude_xy: Sequence[float] | None = None,
    exclude_radius_m: float = 0.10,
) -> int:
    """Count unique occupied XY cells above ``xy`` within ``(z_low, z_high)``."""
    pts = _valid_points(world, exclude_xy=exclude_xy, exclude_radius_m=exclude_radius_m)
    if not pts.size:
        return 0
    in_cyl = (np.linalg.norm(pts[:, :2] - np.asarray(xy[:2], dtype=np.float64), axis=1) < radius_m) & (pts[:, 2] > z_low) & (pts[:, 2] < z_high)
    return int(len(_occupied_xy_cells(pts[in_cyl, :2], cell_m)))


def query_vertical_access(
    points_or_world: np.ndarray,
    target_xy: Sequence[float],
    z_floor: float,
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    exclude_xy: Sequence[float] | None = None,
    exclude_radius_m: float = 0.10,
    cell_m: float = 0.01,
    min_occ_frac: float = 0.15,
) -> tuple[bool, float | None]:
    """Return ``(has_roof, roof_z)`` when overhead occupancy blocks vertical descent."""
    pts = _valid_points(points_or_world, exclude_xy=exclude_xy, exclude_radius_m=exclude_radius_m)
    if not pts.size:
        return False, None
    r_core = min(gripper.palm_half_x_m, 0.5 * gripper.gripper_max_open_m)
    z_lo = float(z_floor) + gripper.finger_length_m
    over = pts[
        (np.linalg.norm(pts[:, :2] - np.asarray(target_xy[:2], dtype=np.float64), axis=1) < r_core)
        & (pts[:, 2] > z_lo)
        & (pts[:, 2] < z_lo + gripper.wrist_clearance_height_m)
    ]
    if not over.size:
        return False, None
    if len(_occupied_xy_cells(over[:, :2], cell_m)) / max(1.0, float(np.pi) * (r_core / cell_m) ** 2) < min_occ_frac:
        return False, None
    return True, float(np.percentile(over[:, 2], 10))


def find_accessible_entry(
    world: np.ndarray,
    place_xyz: Sequence[float],
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
    cam_xy: Sequence[float] | None = None,
    opening_radius_m: float = 0.0,
    exclude_xy: Sequence[float] | None = None,
    cell_m: float = 0.01,
) -> tuple[np.ndarray, float] | None:
    """Return ``(entry_dir_xy, standoff_m)`` if vertical descent is blocked and a side corridor is open."""
    pts = _valid_points(world, exclude_xy=exclude_xy, stride=max(1, min(world.shape[:2]) // 256))
    place_xy, place_z = np.asarray(place_xyz[:2], dtype=np.float64), float(place_xyz[2])
    roofed, _ = query_vertical_access(pts, place_xy, place_z, gripper=gripper, cell_m=cell_m)
    if not roofed:
        return None
    cam_dir = np.array([1.0, 0.0], dtype=float)
    if cam_xy is not None:
        delta = np.asarray(cam_xy[:2], dtype=float) - place_xy
        if (norm := float(np.linalg.norm(delta))) > 1e-4:
            cam_dir = delta / norm

    z_lo = place_z + gripper.finger_length_m
    overhead_cells = _occupied_xy_cells(pts[(pts[:, 2] > z_lo) & (pts[:, 2] < z_lo + gripper.wrist_clearance_height_m), :2], cell_m)
    corr_lo = place_z + 0.5 * gripper.palm_clearance_z_m
    corr_hi = place_z + gripper.palm_clearance_z_m + gripper.finger_length_m
    corridor_cells = _occupied_xy_cells(pts[(pts[:, 2] > corr_lo) & (pts[:, 2] < corr_hi), :2], cell_m)

    standoff_r = max(gripper.palm_half_width_m, min(opening_radius_m, 0.10))
    start = min(round(1.5 * standoff_r, 3), 0.25)
    dists = np.arange(start, max(start + 0.01, 0.251), 0.02)
    clear_limit = 0.10 * float(np.pi) * (standoff_r / cell_m) ** 2
    theta0 = float(np.arctan2(cam_dir[1], cam_dir[0]))
    best: tuple[tuple[int, float, float], np.ndarray, float] | None = None
    for k in range(12):
        ang = theta0 + 2.0 * np.pi * k / 12.0
        cand_dir = np.array([np.cos(ang), np.sin(ang)], dtype=float)
        cand_standoff = next(
            (
                float(d) + 0.02
                for d in dists
                if (int(np.count_nonzero(np.linalg.norm(overhead_cells - (place_xy + float(d) * cand_dir), axis=1) < standoff_r)) if overhead_cells.size else 0) < clear_limit
            ),
            None,
        )
        if cand_standoff is None:
            continue
        blocked = 0
        if corridor_cells.size:
            rel = corridor_cells - place_xy
            along = rel @ cand_dir
            perp = np.abs(rel @ np.array([-cand_dir[1], cand_dir[0]], dtype=float))
            blocked = int(np.count_nonzero((along >= 0.04) & (along <= cand_standoff) & (perp < gripper.palm_half_width_m)))
        corridor_area = max(1.0, (max(0.02, cand_standoff - 0.04) * 2.0 * gripper.palm_half_width_m) / (cell_m ** 2))
        if blocked / corridor_area >= 0.25:
            continue
        score = (blocked, round(cand_standoff, 3), -float(cand_dir @ cam_dir))
        if best is None or score < best[0]:
            best = (score, cand_dir, cand_standoff)
    return (best[1], best[2]) if best is not None else None


def choose_clear_yaw(
    world: np.ndarray,
    waypoints: Sequence[Sequence[float]],
    current_quat: Sequence[float] | None,
    *,
    exclude_mask: np.ndarray | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    cell_m: float | None = None,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> tuple[float, int]:
    """Select the top-down wrist yaw with minimal obstacle overlap across the corridor."""
    heading = 0.0
    if current_quat is not None:
        palm_x = Rotation.from_quat(current_quat).as_matrix()[:, 0]
        if float(np.hypot(palm_x[0], palm_x[1])) > 1e-3:
            heading = float(np.arctan2(palm_x[1], palm_x[0]))
    scene_pts, expanded = _corridor_samples(world, waypoints, exclude_mask, z_floor, z_ceil)
    best: tuple[tuple[int, int], float, int] | None = None
    for offset in (0, 30, -30, 60, -60, 90):
        yaw = float((heading + np.deg2rad(offset) + np.pi) % (2.0 * np.pi) - np.pi)
        overlap = _overlap_for_yaw(scene_pts, expanded, yaw, z_floor, cell_m=cell_m, gripper=gripper)
        if overlap == 0:
            return yaw, 0
        score = (overlap, abs(offset))
        if best is None or score < best[0]:
            best = (score, yaw, overlap)
    assert best is not None
    return best[1], best[2]


def clear_top_grasp_yaw(
    mask: np.ndarray,
    world: np.ndarray,
    source: np.ndarray,
    pick: Sequence[float],
    current_quat: Sequence[float],
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> float | None:
    """Pick a collision-clear top-grasp wrist yaw near ``pick`` when obstacles sit beside the palm."""
    heading = Rotation.from_quat(current_quat).as_matrix()[:2, 0]
    current_yaw = float(np.arctan2(heading[1], heading[0]))
    px, py, pz = float(pick[0]), float(pick[1]), float(pick[2])
    waypoints = [[px, py, pz], [px, py, pz + 0.06], [px, py, pz + 0.12]]
    z_floor, z_ceil, max_jaw = pz + 0.025, pz + 0.28, gripper.gripper_max_open_m * 0.90
    best: tuple[tuple[int, int], float | None] | None = None
    for offset in (0, -15, 15, -30, 30, -45, 45, -60, 60, -75, 75, 90):
        yaw = current_yaw + np.deg2rad(offset)
        if offset != 0:
            jaw_axis = np.array([-np.sin(yaw), np.cos(yaw)])
            if np.ptp(np.percentile(source[:, :2] @ jaw_axis, [3, 97])) > max_jaw:
                continue
        overlap = corridor_palm_overlap(
            world, waypoints, yaw, exclude_mask=mask, z_floor=z_floor, z_ceil=z_ceil, gripper=gripper
        )
        if overlap < 8:
            return None if offset == 0 else float(yaw)
        score = (overlap, abs(offset))
        if best is None or score < best[0]:
            best = (score, None if offset == 0 else float(yaw))
    return best[1] if best is not None else None
