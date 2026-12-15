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

"""Articulated pull, hinged door, and rotary knob RGB-D geometry."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .common import DEFAULT_GRIPPER, GripperGeometry, PullGeometry, finite_points, world_patch


def fit_vertical_plane(
    world: np.ndarray,
    anchors: Sequence[Sequence[int]],
    cam_pos: Sequence[float],
    *,
    max_z_diff: float = 0.11,
    max_xy_dist: float = 0.30,
    ref_xyz: Sequence[float] | None = None,
    require_protrusion: bool = False,
    max_plane_dist: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a camera-facing vertical surface plane around ``anchors`` via SVD consensus."""
    h, w = world.shape[:2]
    cam_xy = np.asarray(cam_pos[:2], dtype=np.float64)
    ref = np.asarray(ref_xyz, dtype=np.float64) if ref_xyz is not None else None
    half, step_r, step_c = max(4, h // 128), max(8, h // 48), max(8, w // 56)

    def _plane_at(pt: Sequence[int]) -> tuple[np.ndarray, np.ndarray] | None:
        pts = finite_points(world_patch(world, [int(pt[0]), int(pt[1])], half))
        if len(pts) < 16:
            return None
        med = np.median(pts, axis=0)
        pts = pts[np.linalg.norm(pts - med, axis=1) < 0.08]
        if len(pts) < 16:
            return None
        _, scale, basis = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
        cand = basis[-1].astype(float)
        if abs(cand[2]) > 0.20 or scale[1] < 0.020 or scale[1] < 3.0 * scale[2]:
            return None
        cand[2] = 0.0
        cand /= np.linalg.norm(cand)
        if float((cam_xy - med[:2]) @ cand[:2]) < 0:
            cand = -cand
        return med, cand

    cands: list[tuple[np.ndarray, np.ndarray]] = []
    for base in anchors:
        br, bc = int(base[0]), int(base[1])
        for dr in (0, -step_r, step_r, -2 * step_r, 2 * step_r):
            for dc in (0, -step_c, step_c, -2 * step_c, 2 * step_c, -3 * step_c, 3 * step_c):
                rr, cc = br + dr, bc + dc
                if not (0 <= rr < h and 0 <= cc < w) or (fit := _plane_at((rr, cc))) is None:
                    continue
                med, ax = fit
                if ref is not None:
                    if abs(float(med[2] - ref[2])) > max_z_diff or float(np.linalg.norm(med[:2] - ref[:2])) > max_xy_dist:
                        continue
                    signed_dist = float((ref[:2] - med[:2]) @ ax[:2])
                    if (require_protrusion and signed_dist < 0.012) or (max_plane_dist is not None and abs(signed_dist) > max_plane_dist):
                        continue
                cands.append((med, ax))
    if not cands:
        return None
    axes = np.stack([c[1] for c in cands])
    agree = (axes @ axes.T) > 0.96
    keep = agree[int(agree.sum(axis=1).argmax())]
    normal = np.median(axes[keep], axis=0)
    normal[2] = 0.0
    if (norm := float(np.linalg.norm(normal))) < 1e-4:
        return None
    normal /= norm
    surf = np.median([c[0] for c, k in zip(cands, keep) if k], axis=0)
    if float((cam_xy - surf[:2]) @ normal[:2]) < 0:
        normal = -normal
    if ref is not None and max_plane_dist is not None and abs(float((ref[:2] - surf[:2]) @ normal[:2])) > max_plane_dist:
        return None
    return surf, normal


def fit_vertical_front(
    face: np.ndarray, center: np.ndarray, *, gripper: GripperGeometry = DEFAULT_GRIPPER
) -> PullGeometry:
    """Fit a vertical sliding face patch relative to a protruding handle center."""
    if len(face) < 12:
        raise ValueError("Insufficient depth on the front")
    surface = np.median(face, axis=0)
    face = face[np.linalg.norm(face - surface, axis=1) < 0.06]
    if len(face) < 12 or np.linalg.norm(center - surface) > 0.20:
        raise ValueError("Select a flat front patch beside the handle")
    _, scale, basis = np.linalg.svd(face - face.mean(axis=0), full_matrices=False)
    axis = basis[-1].astype(float)
    if abs(axis[2]) > 0.20 or scale[1] < 3 * scale[2] or scale[1] < 0.012:
        raise ValueError("Selected patch does not define a vertical front plane")
    axis[2] = 0.0
    axis /= np.linalg.norm(axis)
    protrusion = float((center - surface) @ axis)
    if not 0.009 <= abs(protrusion) <= gripper.finger_length_m + 0.005:
        raise ValueError("Handle depth is inconsistent with the selected front")
    return PullGeometry(surface, center, axis * np.sign(protrusion), abs(protrusion))


def measure_pull_geometry(
    world: np.ndarray,
    handle_point: Sequence[int],
    face_point: Sequence[int] | None = None,
    *,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> PullGeometry:
    """Fit a vertical face around ``handle_point`` and locate its protruding handle."""
    handle_patch = world_patch(world, handle_point, max(1, world.shape[0] // 256))
    anchor = world[int(handle_point[0]), int(handle_point[1])].astype(np.float64)
    handle = finite_points(handle_patch[np.linalg.norm(handle_patch - anchor, axis=1) < 0.012])
    if len(handle) < 3:
        raise ValueError("Insufficient depth on the handle")
    center, radius = np.median(handle, axis=0), max(2, world.shape[0] // 100)
    if face_point is not None:
        return fit_vertical_front(finite_points(world_patch(world, face_point, radius)), center, gripper=gripper)

    row, col = int(handle_point[0]), int(handle_point[1])
    height, width = world.shape[:2]
    candidates = []
    for r in range(max(0, row - 7 * radius), min(height, row + 7 * radius + 1), radius):
        for c in range(max(0, col - 7 * radius), min(width, col + 7 * radius + 1), radius):
            if abs(float(world[r, c, 2]) - center[2]) > 0.023:
                continue
            try:
                cand = fit_vertical_front(finite_points(world_patch(world, [r, c], radius)), center, gripper=gripper)
            except ValueError:
                continue
            if np.linalg.norm(cand.surface - center) <= 0.11 and abs(cand.surface[2] - center[2]) <= 0.023:
                candidates.append(cand)

    if candidates:
        axes = np.stack([c.axis for c in candidates])
        offsets = np.array([c.protrusion for c in candidates])
        agreement = (axes @ axes.T > 0.985) & (np.abs(offsets[:, None] - offsets) < 0.008)
        votes = agreement.sum(axis=1)
        best = votes.argmax()
        if votes[best] >= 3 and 2 * votes[best] > len(candidates):
            consistent = agreement[best]
            axis = np.median(axes[consistent], axis=0)
            axis /= np.linalg.norm(axis)
            protrusion = float(np.median(offsets[consistent]))
            surface = min(
                (c.surface for c, keep in zip(candidates, consistent, strict=True) if keep),
                key=lambda pt: abs(np.linalg.norm(pt - center) - 0.04),
            )
            surface = surface + (float((center - surface) @ axis) - protrusion) * axis
            return PullGeometry(surface, center, axis, protrusion)
    raise ValueError("Front plane is ambiguous. Select face_point on the same moving panel")


def nearby_handle_front(
    world: np.ndarray, point: Sequence[int], *, gripper: GripperGeometry = DEFAULT_GRIPPER
) -> tuple[list[int], PullGeometry] | None:
    """Search a small neighborhood around ``point`` for a consistent handle+front fit."""
    row, col = int(point[0]), int(point[1])
    height, width = world.shape[:2]
    if not (0 <= row < height and 0 <= col < width):
        return None
    stride, candidates = max(1, min(height, width) // 64), []
    for dr in (-stride, 0, stride):
        for dc in (-stride, 0, stride):
            if dr == dc == 0:
                continue
            sample = [row + dr, col + dc]
            try:
                candidates.append((dr * dr + dc * dc, sample, measure_pull_geometry(world, sample, gripper=gripper)))
            except ValueError:
                continue
    for _, sample, geom in sorted(candidates, key=lambda c: c[0]):
        if any(
            float(geom.axis @ o.axis) < -0.985
            and abs(float((o.handle - geom.surface) @ geom.axis)) < 0.008
            and abs(float((o.surface - geom.handle) @ geom.axis)) < 0.008
            for _, _, o in candidates
        ):
            continue
        votes = sum(
            float(geom.axis @ o.axis) > 0.985
            and abs(float((o.surface - geom.surface) @ geom.axis)) < 0.008
            and abs(float(o.handle[2] - geom.handle[2])) < 0.012
            for _, _, o in candidates
        )
        if votes >= 3 and 2 * votes > len(candidates):
            return sample, geom
    return None


def front_band_shifts(world: np.ndarray, geometry: PullGeometry, expected_m: float) -> dict[float, float]:
    """Measure surface depth along two vertical bands above and below the handle."""
    delta, axis = world.reshape(-1, 3) - geometry.surface, geometry.axis
    depth, tangent, height = delta[:, 0] * axis[0] + delta[:, 1] * axis[1], delta[:, 0] * axis[1] - delta[:, 1] * axis[0], delta[:, 2]
    nearby = (abs(tangent) < 0.045) & (abs(depth - expected_m) < 0.012)
    shifts = {}
    for level in (-0.022, 0.022):
        band = nearby & (abs(height - level) < 0.010)
        if np.count_nonzero(band) < 20:
            continue
        shift = float(np.median(depth[band]))
        on_plane = band & (abs(depth - shift) < 0.004)
        if np.count_nonzero(on_plane) >= 12 and np.ptp(tangent[on_plane]) >= 0.012 and np.ptp(height[on_plane]) >= 0.008:
            shifts[level] = shift
    return shifts


def low_handle_grasp_pose(world: np.ndarray, geometry: PullGeometry) -> tuple[np.ndarray, Rotation] | None:
    """Compute a side-tilted grasp pose when a horizontal bar sits above a low support."""
    delta = finite_points(world[::2, ::2].reshape(-1, 3)) - geometry.handle
    lateral = np.cross(geometry.axis, [0, 0, 1])
    tangent, outward, below = delta @ lateral, delta @ geometry.axis, delta[:, 2]
    support = below[(outward > 0.04) & (outward < 0.20) & (np.abs(tangent) < 0.09) & (below < -0.025) & (below > -0.20)]
    if len(support) < 25 or np.percentile(support, 20) < -0.080:
        return None
    bar = tangent[(np.abs(outward) < 0.008) & (np.abs(below) < 0.009) & (np.abs(tangent) < 0.12)]
    if len(bar) < 35:
        return None
    left, right = np.percentile(bar, [3, 97])
    if not 0.045 <= right - left <= 0.125:
        return None
    contact = geometry.handle + (left + 0.85 * (right - left)) * lateral + 0.002 * geometry.axis
    front = Rotation.from_matrix(np.column_stack((lateral, np.array([0.0, 0.0, 1.0]), -geometry.axis)))
    wrist = Rotation.from_rotvec(np.deg2rad(10) * lateral) * front * Rotation.from_euler("z", -np.pi / 2)
    return contact, wrist


def connected_surface_extent(
    plane_t: np.ndarray, direction: float, *, bin_m: float = 0.02, max_gap_bins: int = 2, min_bin_pts: int = 4
) -> tuple[float, int]:
    """Walk outward along a coordinate axis from 0 until the planar surface ends."""
    vals = plane_t * direction
    vals = vals[vals >= -0.01]
    if not len(vals):
        return 0.0, 0
    max_b = int(np.ceil(min(0.60, float(vals.max())) / bin_m)) + 1
    counts = np.bincount(np.clip((vals / bin_m).astype(int), 0, max_b), minlength=max_b + 1)
    gap = farthest = total = 0
    for b in range(max_b + 1):
        if counts[b] >= min_bin_pts:
            farthest, total, gap = b, total + int(counts[b]), 0
        elif (gap := gap + 1) > max_gap_bins:
            break
    return float((farthest + 0.5) * bin_m), total


def snap_off_tabletop(world: np.ndarray, pt: Sequence[int], table_z: float) -> list[int] | None:
    """Shift a pixel near a tabletop boundary onto the nearest elevated vertical structure."""
    h, w = world.shape[:2]
    pt_i = [int(pt[0]), int(pt[1])]
    valid = finite_points(world_patch(world, pt_i, max(3, h // 80)))
    if len(valid) and float(np.median(valid[:, 2])) > table_z + 0.035:
        return pt_i
    rad = max(8, int(0.04 * min(h, w)))
    r0, r1 = max(0, pt_i[0] - rad), min(h, pt_i[0] + rad + 1)
    c0, c1 = max(0, pt_i[1] - rad), min(w, pt_i[1] + rad + 1)
    sub = world[r0:r1, c0:c1]
    elevated = np.isfinite(sub).all(axis=2) & (np.abs(sub).sum(axis=2) > 0) & (sub[..., 2] >= table_z + 0.035)
    if not elevated.any():
        return None
    rr, cc = np.where(elevated)
    idx = int(np.argmin((r0 + rr - pt_i[0]) ** 2 + (c0 + cc - pt_i[1]) ** 2))
    return [int(r0 + rr[idx]), int(c0 + cc[idx])]


def body_side_normal(world: np.ndarray, handle_xyz: np.ndarray, cam_normal: np.ndarray) -> np.ndarray:
    """Determine which side of an open door holds the cabinet body for closing."""
    stride = max(1, min(world.shape[:2]) // 160)
    sub = finite_points(world[::stride, ::stride, :3].reshape(-1, 3))
    rel = sub[np.abs(sub[:, 2] - handle_xyz[2]) < 0.12, :2] - handle_xyz[:2]
    dist = np.linalg.norm(rel, axis=1)
    near = rel[(dist > 0.08) & (dist < 0.45)]
    if not len(near):
        return cam_normal
    along = near @ cam_normal[:2]
    return -cam_normal if int(np.count_nonzero(along < -0.06)) > int(np.count_nonzero(along > 0.06)) else cam_normal


def fit_hinged_door_plane(
    world: np.ndarray,
    handle_point: Sequence[int],
    door_point: Sequence[int] | None,
    cam_pos: Sequence[float],
    *,
    require_protrusion: bool = False,
    gripper: GripperGeometry = DEFAULT_GRIPPER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Fit a camera-facing door plane and elevated handle point from RGB-D."""
    h, w = world.shape[:2]
    r = max(3, h // 80)
    hp = [int(handle_point[0]), int(handle_point[1])]
    dp = [int(door_point[0]), int(door_point[1])] if door_point is not None else None
    if any(not (0 <= pt[0] < h and 0 <= pt[1] < w) for pt in [hp] + ([dp] if dp is not None else [])):
        return None
    stride = max(1, min(h, w) // 128)
    sub_z = world[::stride, ::stride, 2]
    fin_z = sub_z[np.isfinite(sub_z)]
    if not len(fin_z):
        return None
    z_bins = np.floor(fin_z / 0.01).astype(int)
    bin_vals, bin_counts = np.unique(z_bins, return_counts=True)
    max_idx = int(np.argmax(bin_counts))
    mode_z = float(np.median(fin_z[z_bins == int(bin_vals[max_idx])]))
    table_z = mode_z if (bin_counts[max_idx] / len(fin_z) >= 0.20 and mode_z <= float(np.percentile(fin_z, 50)) + 0.01) else None
    if table_z is not None:
        if (snapped_handle := snap_off_tabletop(world, hp, table_z)) is None:
            return None
        hp = snapped_handle
        if dp is not None:
            dp = snap_off_tabletop(world, dp, table_z)
    anchors = [hp] + ([dp] if dp is not None else [])

    def _elev_xyz(pt: Sequence[int]) -> np.ndarray | None:
        if not len(pts := finite_points(world_patch(world, pt, r))):
            return None
        elev = pts[pts[:, 2] >= table_z + 0.035] if table_z is not None else pts
        return np.median(elev if len(elev) else pts, axis=0)

    if (handle_xyz := _elev_xyz(hp)) is None:
        return None
    door_xyz = _elev_xyz(dp) if dp is not None else None
    bases = list(anchors) if require_protrusion else list(reversed(anchors))
    fit = fit_vertical_plane(world, bases, cam_pos, ref_xyz=handle_xyz, require_protrusion=require_protrusion)
    normal: np.ndarray | None = fit[1] if fit is not None else None
    if normal is None and require_protrusion:
        if (fallback := fit_vertical_plane(world, bases, cam_pos, ref_xyz=handle_xyz, require_protrusion=False)) is not None:
            plane_med, normal = fallback
            s_step = max(1, min(h, w) // 512)
            valid = finite_points(world[::s_step, ::s_step, :3].reshape(-1, 3))
            if table_z is not None:
                valid = valid[valid[:, 2] >= table_z + 0.035]
            near = valid[(np.linalg.norm(valid[:, :2] - handle_xyz[:2], axis=1) < 0.14) & (np.abs(valid[:, 2] - handle_xyz[2]) < 0.12)]
            if len(prot := near[(near - plane_med) @ normal >= 0.010]) >= 6:
                handle_xyz = np.median(prot, axis=0)
    if normal is None:
        try:
            normal = measure_pull_geometry(world, hp, dp, gripper=gripper).axis
        except ValueError:
            if dp is None and (nearby := nearby_handle_front(world, hp, gripper=gripper)) is not None:
                normal = nearby[1].axis
    if normal is None:
        return None
    axis = np.asarray(normal, dtype=float).copy()
    axis[2] = 0.0
    if (norm := float(np.linalg.norm(axis))) < 1e-4 or (table_z is not None and float(handle_xyz[2]) < table_z + 0.035):
        return None
    axis /= norm
    if float((np.asarray(cam_pos[:2], dtype=float) - handle_xyz[:2]) @ axis[:2]) < 0:
        axis = -axis
    return handle_xyz, axis, door_xyz


def measure_hinged_door_geometry(
    world: np.ndarray,
    handle_xyz: np.ndarray,
    cam_normal: np.ndarray,
    door_xyz: np.ndarray | None,
    action: str,
    hinge_side: str | None,
) -> dict[str, Any]:
    """Infer door plane offset, hinge direction, radius, height, and sweep sign."""
    up = np.array([0.0, 0.0, 1.0])
    tangent = np.array([-cam_normal[1], cam_normal[0], 0.0], dtype=float)
    tangent /= np.linalg.norm(tangent)
    sub = finite_points(world[:: max(1, min(world.shape[:2]) // 512), :: max(1, min(world.shape[:2]) // 512), :3].reshape(-1, 3))
    local = sub[np.linalg.norm(sub[:, :2] - handle_xyz[:2], axis=1) < 0.35]
    table_z = float(np.percentile(local[:, 2], 5)) if len(local) >= 20 else float(handle_xyz[2] - 0.15)
    above_table = sub[:, 2] > table_z + 0.025
    rel = sub - handle_xyz
    dz, dt, dn = rel[:, 2], rel @ tangent, rel @ cam_normal
    slab = above_table & (np.abs(dz) < 0.08) & (np.abs(dt) < 0.60) & (dn > -0.10) & (dn < 0.05)

    plane_dn = -0.025 if action == "open" else 0.0
    pos_ext = neg_ext = 0.0
    pos_n = neg_n = 0
    door_top_z, door_mid_z = float(handle_xyz[2] + 0.06), float(handle_xyz[2])
    if slab.any():
        hist, edges = np.histogram(dn[slab], bins=np.linspace(-0.08, 0.04, 25))
        if int(hist[peak_i := int(np.argmax(hist))]) > 0:
            plane_dn = float(0.5 * (edges[peak_i] + edges[peak_i + 1]))
        plane_t = dt[slab & (np.abs(dn - plane_dn) < 0.020)]
        min_pts = max(2, world.shape[0] // 256)
        pos_ext, pos_n = connected_surface_extent(plane_t, 1.0, min_bin_pts=min_pts)
        neg_ext, neg_n = connected_surface_extent(plane_t, -1.0, min_bin_pts=min_pts)
        door_z_pts = sub[above_table & (np.abs(dn - plane_dn) < 0.020) & (np.abs(dt) < 0.45) & (np.abs(dz) < 0.25)]
        if len(door_z_pts) >= 12:
            dz_plane = door_z_pts[:, 2] - float(handle_xyz[2])
            up_ext, _ = connected_surface_extent(dz_plane, 1.0, bin_m=0.02, max_gap_bins=1, min_bin_pts=min_pts)
            dn_ext, _ = connected_surface_extent(dz_plane, -1.0, bin_m=0.02, max_gap_bins=1, min_bin_pts=min_pts)
            z_band = door_z_pts[(dz_plane >= -dn_ext - 0.01) & (dz_plane <= up_ext + 0.01), 2]
            if len(z_band) >= 12:
                z_lo, z_hi = np.percentile(z_band, [2, 98])
                door_top_z, door_mid_z = float(z_hi), float(0.5 * (z_lo + z_hi))

    left_hinge = np.cross(cam_normal, up)
    pos_side = float(tangent[:2] @ (-left_hinge if hinge_side == "right" else left_hinge)[:2]) >= 0
    close_dir = body_side_normal(world, handle_xyz, cam_normal) if action == "close" else cam_normal

    if action == "close":
        dn_c = rel @ close_dir
        junc_base = (sub[:, 2] > table_z + 0.035) & (dn_c > 0.02) & (dn_c < 0.16) & (np.abs(dz) < 0.12)
        pos_junc = int(np.count_nonzero(junc_base & (np.abs(dt - pos_ext) < 0.08)))
        neg_junc = int(np.count_nonzero(junc_base & (np.abs(dt + neg_ext) < 0.08)))
        body_mask = (sub[:, 2] > table_z + 0.035) & (dn_c > 0.06) & (dn_c < 0.35) & (np.abs(dt) < 0.50)
        pos_body = int(np.count_nonzero(dt[body_mask] > 0.03))
        neg_body = int(np.count_nonzero(dt[body_mask] < -0.03))
        high_ext, low_ext = max(pos_ext, neg_ext), min(pos_ext, neg_ext)
        if max(pos_junc, neg_junc) >= 15 and max(pos_junc, neg_junc) >= 2 * max(min(pos_junc, neg_junc), 1):
            choose_pos = pos_junc >= neg_junc
        elif max(pos_body, neg_body) >= 15 and max(pos_body, neg_body) >= 2 * max(min(pos_body, neg_body), 1):
            choose_pos = pos_body >= neg_body
        elif high_ext >= 0.10 and high_ext >= 1.8 * max(low_ext, 1e-4):
            choose_pos = pos_ext >= neg_ext
        elif door_xyz is not None and abs(float((door_xyz - handle_xyz) @ tangent)) > 0.03:
            choose_pos = float((door_xyz - handle_xyz) @ tangent) > 0
        else:
            choose_pos = pos_side if hinge_side is not None else (pos_n >= neg_n)
    else:
        if (
            hinge_side is None
            and door_xyz is not None
            and abs(float(door_xyz[2] - handle_xyz[2])) <= 0.06
            and abs(float((door_xyz[:2] - handle_xyz[:2]) @ cam_normal[:2])) <= 0.06
            and abs(float((door_xyz - handle_xyz) @ tangent)) > 0.03
        ):
            choose_pos = float((door_xyz - handle_xyz) @ tangent) > 0
        elif hinge_side is not None and min(pos_ext, neg_ext) > 0.0 and (max(pos_ext, neg_ext) / max(min(pos_ext, neg_ext), 1e-4) < 1.35):
            choose_pos = pos_side
        elif max(pos_ext, neg_ext) >= 0.10:
            choose_pos = (pos_ext > neg_ext) if abs(pos_ext - neg_ext) >= 0.03 else (pos_n >= neg_n)
        else:
            choose_pos = pos_side

    hinge_dir = tangent if choose_pos else -tangent
    measured_ext, free_ext = (pos_ext, neg_ext) if choose_pos else (neg_ext, pos_ext)
    radius_m = float(np.clip(measured_ext, 0.10, 0.60))
    if action == "close" and slab.any():
        dn_c, t_hinge = rel @ close_dir, rel @ hinge_dir
        body_junc = t_hinge[
            (sub[:, 2] >= door_mid_z - 0.02) & (np.abs(dz) < 0.12) & (dn_c > 0.04) & (dn_c < 0.22)
            & (t_hinge >= max(0.10, 0.5 * measured_ext)) & (t_hinge <= measured_ext + 0.03)
        ]
        if len(body_junc) >= 12 and (junc_p50 := float(np.percentile(body_junc, 50))) >= 0.10:
            radius_m = float(np.clip(min(radius_m, junc_p50), 0.10, 0.60))

    sweep_dir = close_dir if action == "close" else cam_normal
    swing_sign = 1.0 if float(sweep_dir[0] * hinge_dir[1] - sweep_dir[1] * hinge_dir[0]) >= 0 else -1.0
    return {
        "sub": sub, "tangent": tangent, "plane_dn": plane_dn, "hinge_dir": hinge_dir,
        "radius_m": radius_m, "close_dir": close_dir, "swing_sign": swing_sign,
        "pivot_depth": min(plane_dn - 0.02, -0.02), "door_top_z": door_top_z,
        "door_mid_z": door_mid_z, "free_ext": free_ext,
    }


def measure_hinged_handle_grasp(
    geom: dict[str, Any], handle_xyz: np.ndarray, cam_normal: np.ndarray, *, gripper: GripperGeometry = DEFAULT_GRIPPER
) -> tuple[float, float, float]:
    """Measure protruding handle cluster to derive grasp Z, protrusion, and yaw."""
    sub, tangent, plane_dn = geom["sub"], geom["tangent"], geom["plane_dn"]
    rel = sub - handle_xyz
    dt, dn, dz = rel @ tangent, rel @ cam_normal, rel[:, 2]
    h_mask = (np.abs(dz) < 0.16) & (np.abs(dt) < 0.035) & (dn > plane_dn + 0.010) & (dn < 0.08)
    pts = sub[h_mask]
    if len(pts) < 6:
        return float(handle_xyz[2]), 0.0, float(np.arctan2(cam_normal[1], cam_normal[0]))
    z_lo, z_hi = np.percentile(pts[:, 2], [2, 98])
    span_t = float(np.percentile(dt[h_mask], 98) - np.percentile(dt[h_mask], 2))
    protrusion = float(max(0.0, np.median(dn[h_mask] - plane_dn)))
    if float(z_hi - z_lo) > 1.3 * max(span_t, 0.01):
        return float(max(0.5 * (z_lo + z_hi), z_hi - gripper.finger_engage_m)), protrusion, float(np.arctan2(cam_normal[1], cam_normal[0]))
    return float(0.5 * (z_lo + z_hi)), protrusion, float(np.arctan2(tangent[1], tangent[0]))


def measure_knob_pedestal(
    world: np.ndarray, knob_point: Sequence[int], *, gripper: GripperGeometry = DEFAULT_GRIPPER, min_deck_clearance_m: float = 0.008
) -> tuple[np.ndarray, float, float | None, float] | str:
    """Measure knob top position, deck height, adaptive grasp Z, and optional ridge yaw."""
    row, col = int(knob_point[0]), int(knob_point[1])
    h, w = world.shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        return "knob_point is outside the observation"
    r = max(4, h // 64)
    if len(valid := finite_points(world_patch(world, [row, col], r))) < 8:
        return "Selected knob_point has insufficient valid depth"
    center_px = world[row, col].astype(np.float64)
    if not (np.isfinite(center_px).all() and np.abs(center_px).sum() > 0):
        center_px = np.median(valid, axis=0)
    near = valid[np.linalg.norm(valid[:, :2] - center_px[:2], axis=1) < 0.04]
    near = near if len(near) >= 6 else valid
    knob_top_z, rough_xy = float(np.percentile(near[:, 2], 95)), np.median(near[:, :2], axis=0)

    ring_valid = finite_points(world_patch(world, [row, col], max(r * 3, h // 16)))
    dxy_ring = np.linalg.norm(ring_valid[:, :2] - rough_xy, axis=1)
    annulus = ring_valid[(dxy_ring >= 0.03) & (dxy_ring <= 0.08) & (ring_valid[:, 2] > knob_top_z - 0.08) & (ring_valid[:, 2] < knob_top_z - 0.004)]
    if len(annulus) >= 10:
        deck_z = float(np.median(annulus[:, 2]))
        knob_height = max(0.006, knob_top_z - deck_z)
    else:
        deck_z = float(np.percentile(near[:, 2], 10))
        knob_height = max(knob_top_z - deck_z, 2.0 * gripper.finger_engage_m)

    elevated_mask = (dxy_ring < 0.04) & (ring_valid[:, 2] > deck_z + 0.004)
    ridge = ring_valid[elevated_mask] if int(np.count_nonzero(elevated_mask)) >= 6 else near[near[:, 2] >= max(deck_z + 0.004, knob_top_z - 0.5 * knob_height)]
    bar_yaw: float | None = None
    knob_xy = np.median(ridge[:, :2], axis=0) if len(ridge) >= 4 else rough_xy
    if len(ridge) >= 6:
        _, svals, vh = np.linalg.svd(ridge[:, :2] - ridge[:, :2].mean(axis=0), full_matrices=False)
        if svals[1] > 1e-6 and svals[0] / svals[1] >= 1.5:
            bar_yaw = float(np.arctan2(vh[0, 1], vh[0, 0]))

    knob_xyz = np.array([float(knob_xy[0]), float(knob_xy[1]), knob_top_z], dtype=float)
    grasp_z = max(deck_z + min_deck_clearance_m, knob_top_z - min(0.5 * knob_height, gripper.finger_engage_m))
    return knob_xyz, grasp_z, bar_yaw, knob_height
