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

"""Offline contracts for the shared RGB-D geometry kernel and tabletop SoM."""

from __future__ import annotations

import numpy as np
import pytest

from components.tools.rgbd.geometry.articulated import (
    fit_hinged_door_plane,
    fit_vertical_front,
    fit_vertical_plane,
    measure_hinged_door_geometry,
    measure_knob_pedestal,
    measure_pull_geometry,
)
from components.tools.rgbd.geometry.clearance import (
    clear_top_grasp_yaw,
    find_accessible_entry,
    query_vertical_access,
)
from components.tools.rgbd.geometry.common import estimate_support_height, extract_mask_body
from components.tools.rgbd.geometry.grasp import measure_mask_world, measure_transfer_pose
from robots.libero.som import build_tabletop_som, hovering_arm_mask


def _se2(pts: np.ndarray, theta: float, shift: tuple[float, float, float]) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    out = pts.copy()
    x, y = pts[..., 0], pts[..., 1]
    out[..., 0] = c * x - s * y + shift[0]
    out[..., 1] = s * x + c * y + shift[1]
    out[..., 2] = pts[..., 2] + shift[2]
    return out


def test_common_support_height_and_extract_mask_body():
    r, c = np.mgrid[-60:61, -60:61] * 0.002
    mask = (np.abs(r) <= 0.025) & (np.abs(c) <= 0.030)
    world = np.stack((c, r, np.where(mask, 0.96, 0.90)), axis=-1).astype(np.float32)
    rows, cols = np.where(mask)
    assert estimate_support_height(mask, world, rows, cols, 0.96) == pytest.approx(0.90, abs=0.003)
    body = extract_mask_body(mask, world)
    assert body is not None and body["table_z"] == pytest.approx(0.90, abs=0.003) and body["rim_z"] == pytest.approx(0.96, abs=0.003)


@pytest.mark.parametrize("side", [-1, 1])
def test_grasp_top_narrow_rim_tilt_and_support(side):
    # Top grasp + narrow neck + elongated yaw
    rng = np.random.default_rng(7)
    elong = np.column_stack([rng.uniform(-0.009, 0.009, 250), rng.uniform(-0.025, 0.025, 250), np.full(250, 0.14)])
    assert abs(abs(measure_transfer_pose(elong, "top_grasp", support_z=0.0)["yaw"]) - np.pi / 2) < 0.15
    sq = np.column_stack([rng.uniform(-0.016, 0.016, 250), rng.uniform(-0.017, 0.017, 250), np.full(250, 0.14)])
    assert "yaw" not in measure_transfer_pose(sq, "top_grasp", support_z=0.0)

    bx, bz = np.meshgrid(np.linspace(-0.015, 0.015, 16), np.linspace(0.92, 0.99, 24))
    bottle = np.column_stack([bx.ravel(), np.full(bx.size, 0.10), bz.ravel()])
    assert "xyz" in measure_transfer_pose(bottle, "top_grasp", support_z=0.90)

    # Hollow rim + wide sparse rim + obstacle tilt_away_xy
    grid = np.linspace(-0.10, 0.10, 101)
    x, y = np.meshgrid(grid, grid)
    rad = np.hypot(x, y)
    world = np.stack((x, y + 0.2, np.full_like(x, 0.9)), axis=-1)
    mask = rad < 0.055
    world[mask, 2] = 0.92
    world[mask & (rad >= 0.045), 2] = 0.955
    grasp = measure_mask_world(mask, world, measure="adaptive_grasp", approach_xyz=[0.0, 0.0, 1.1])["measurement"]
    assert grasp["xyz"][1] < 0.17 and grasp["xyz"][2] == pytest.approx(0.94)
    assert "tilt_away_xy" not in grasp

    obs = (rad >= 0.062) & (rad <= 0.092) & (y < 0.03)
    world[obs, 2] = 1.04
    obs_grasp = measure_mask_world(mask, world, measure="adaptive_grasp", approach_xyz=[0.0, 0.0, 1.1])["measurement"]
    assert "tilt_away_xy" in obs_grasp and obs_grasp["tilt_away_xy"][1] > 0.0

    # Raised neighbor yaw avoidance on low block
    rows, cols = np.mgrid[-90:91, -90:91] * 0.0015
    b_mask = (np.abs(cols) < 0.04) & (np.abs(rows) < 0.02)
    nbr = (cols - side * 0.045) ** 2 + (rows - 0.085) ** 2 < 0.02 ** 2
    b_world = np.stack((cols, rows, 0.018 * b_mask + 0.11 * nbr), axis=-1)
    yaw_res = measure_mask_world(b_mask, b_world, measure="adaptive_grasp", approach_quat=[1.0, 0.0, 0.0, 0.0])["measurement"]
    assert 0 < side * yaw_res["yaw"] <= np.pi / 4
    b_world[nbr, 2] = 0.0
    assert "yaw" not in measure_mask_world(b_mask, b_world, measure="adaptive_grasp", approach_quat=[1.0, 0.0, 0.0, 0.0])["measurement"]

    # Flat vs sloped support surface
    world[..., 2] = 0.915
    assert measure_mask_world(mask, world, measure="support_surface")["measurement"]["xyz"] == pytest.approx([0.0, 0.2, 0.915])
    world[..., 2] += x
    assert "error" in measure_mask_world(mask, world, measure="support_surface")["measurement"]


def test_clearance_vertical_access_and_horizontal_entry():
    gx, gy = np.meshgrid(np.linspace(-0.20, 0.25, 45), np.linspace(-0.20, 0.20, 40))
    table = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.90)])
    # Roof at z=1.08 covering place=(0, 0, 0.90), open only on +X side
    sx, sy = np.meshgrid(np.linspace(-0.18, 0.04, 24), np.linspace(-0.18, 0.18, 24))
    shelf = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 1.08)])
    wall = np.column_stack([np.full(400, -0.16), np.linspace(-0.18, 0.18, 400), np.linspace(0.90, 1.08, 400)])
    pts = np.vstack([table, shelf, wall])
    roofed, cz = query_vertical_access(pts, [0.0, 0.0], 0.90)
    assert roofed and cz == pytest.approx(1.08, abs=0.01)

    side = int(np.ceil(np.sqrt(len(pts))))
    world = np.zeros((side, side, 3), dtype=np.float32)
    world.reshape(-1, 3)[: len(pts)] = pts
    entry = find_accessible_entry(world, [0.0, 0.0, 0.90], cam_xy=[0.5, 0.0])
    assert entry is not None and entry[0][0] > 0.7

    # Open cavity without roof should NOT trigger roofed access
    open_pts = np.vstack([table, wall])
    assert query_vertical_access(open_pts, [0.0, 0.0], 0.90) == (False, None)


def test_articulated_pull_door_and_knob_geometry():
    xs, zs = np.meshgrid(np.linspace(-0.04, 0.04, 8), np.linspace(0.92, 0.98, 8))
    handle = np.array([0.0, 0.056, 0.953])
    deep_wall = np.column_stack([xs.ravel(), np.full(xs.size, 0.124), zs.ravel()])
    with pytest.raises(ValueError, match="Handle depth is inconsistent"):
        fit_vertical_front(deep_wall, handle)
    front_face = np.column_stack([xs.ravel(), np.full(xs.size, 0.078), zs.ravel()])
    fitted = fit_vertical_front(front_face, handle)
    assert abs(fitted.axis[1]) > 0.99 and fitted.protrusion == pytest.approx(0.022, abs=1e-4)

    # Vertical plane ref_xyz filter + hinged door plane protrusion snapping
    h, w = 256, 256
    world = np.zeros((h, w, 3), dtype=np.float32)
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    world[..., 0], world[..., 1], world[..., 2] = -0.10, (cols - 128) * 0.002, 1.0 - (rows - 128) * 0.002
    assert fit_vertical_plane(world, [[128, 128]], [0.6, 0.0, 1.5], ref_xyz=[-0.02, 0.0, 1.0], max_plane_dist=0.05) is None
    assert fit_vertical_plane(world, [[128, 128]], [0.6, 0.0, 1.5], ref_xyz=[-0.07, 0.0, 1.0], max_plane_dist=0.05) is not None

    # Door close prefers hinge-body junction & knob pedestal ridge yaw
    yy, zz = np.meshgrid(np.linspace(-0.14, 0.20, 35), np.linspace(0.92, 1.08, 17))
    door_pts = np.column_stack([np.zeros_like(yy).ravel(), yy.ravel(), zz.ravel()])
    tx, ty = np.meshgrid(np.linspace(-0.25, 0.15, 15), np.linspace(-0.25, 0.30, 15))
    table_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 0.85)])
    bx, by, bz = np.meshgrid(np.linspace(-0.14, -0.04, 6), np.linspace(0.16, 0.24, 6), np.linspace(0.92, 1.08, 6))
    all_pts = np.vstack([door_pts, table_pts, np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])])
    side = int(np.ceil(np.sqrt(len(all_pts))))
    d_world = np.zeros((side, side, 3), dtype=np.float32)
    d_world.reshape(-1, 3)[: len(all_pts)] = all_pts
    d_geom = measure_hinged_door_geometry(d_world, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, -0.10, 1.0]), "close", None)
    assert d_geom["hinge_dir"][1] > 0.9 and d_geom["free_ext"] >= 0.12

    # Knob pedestal
    k_world = np.stack(((cols - 128) * 0.002, (rows - 128) * 0.002, np.full((h, w), 0.90, dtype=np.float32)), axis=-1)
    knob_ridge = (np.abs(rows - 128) <= 3) & (np.abs(cols - 128) <= 8)
    k_world[knob_ridge, 2] = 0.935
    k_res = measure_knob_pedestal(k_world, [128, 128])
    assert not isinstance(k_res, str) and k_res[0][2] == pytest.approx(0.935) and k_res[2] is not None


@pytest.mark.parametrize("angle", [0.4, -1.1, 2.2])
def test_se2_invariance_across_geometry_solvers(angle):
    c, s = np.cos(angle), np.sin(angle)
    shift = (0.25, -0.15, 0.40)

    def r2(v):
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

    # 1. Grasp yaw rotates cleanly under SE(2)
    rx, ry = np.mgrid[-20:21, -20:21] * 0.002
    elong = np.column_stack([rx.ravel() * 0.4, ry.ravel(), np.full(rx.size, 0.15)])
    g0 = measure_transfer_pose(elong, "top_grasp", support_z=0.0)
    g1 = measure_transfer_pose(_se2(elong, angle, shift), "top_grasp", support_z=shift[2])
    assert abs(np.cos(g0["yaw"] + angle - g1["yaw"])) > 0.98

    # 2. Horizontal entry direction rotates cleanly under SE(2)
    gx, gy = np.meshgrid(np.linspace(-0.20, 0.25, 40), np.linspace(-0.20, 0.20, 36))
    base = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.90)])
    sx, sy = np.meshgrid(np.linspace(-0.18, 0.04, 20), np.linspace(-0.18, 0.18, 20))
    pts = np.vstack([base, np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 1.08)])])
    sd = int(np.ceil(np.sqrt(len(pts))))
    w0, w1 = np.zeros((sd, sd, 3), dtype=np.float32), np.zeros((sd, sd, 3), dtype=np.float32)
    w0.reshape(-1, 3)[: len(pts)] = pts
    w1.reshape(-1, 3)[: len(pts)] = _se2(pts, angle, shift)
    e0 = find_accessible_entry(w0, [0.0, 0.0, 0.90], cam_xy=[0.5, 0.0])
    e1 = find_accessible_entry(w1, _se2(np.array([[0.0, 0.0, 0.90]]), angle, shift)[0], cam_xy=r2([0.5, 0.0]) + np.array(shift[:2]))
    assert e0 is not None and e1 is not None and float(r2(e0[0]) @ e1[0]) > 0.90


def test_hovering_arm_mask_and_build_tabletop_som():
    rows, cols = np.indices((128, 128))
    world = np.stack((cols * 0.005, rows * 0.005, np.full((128, 128), 0.90, dtype=np.float32)), axis=-1)
    world[20:42, 20:42, 2] = 0.94
    world[70:95, 70:95, 2] = 1.15  # hovering arm near eef
    eef = np.array([0.41, 0.41, 1.18])
    arm = hovering_arm_mask(world, eef, radius_m=0.18)
    assert arm is not None and arm[82, 82] and not arm[30, 30]
    som_rgb, meta = build_tabletop_som(np.zeros((128, 128, 3), dtype=np.uint8), world, eef_pos=eef)
    assert som_rgb.shape == (128, 128, 3) and meta["table_z"] == pytest.approx(0.90, abs=0.01)
    assert len(meta["regions"]) == 1 and 18 <= meta["regions"][0]["point"][0] <= 44
