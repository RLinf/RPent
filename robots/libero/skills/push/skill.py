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

"""Closed-loop 2-DoF tabletop push skill with corridor clearance and visual servoing."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import Annotated, Any

import numpy as np
from PIL import Image
from pydantic import Field
from scipy.ndimage import binary_dilation, label

from components.tools.rgbd.geometry.clearance import choose_clear_yaw
from components.tools.rgbd.geometry.common import extract_mask_body
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.base import (
    PANDA_SPEC,
    SkillBinding,
    SkillContext,
    bind_skill_tool,
    carry_hops,
    error_result,
    move_pose_clear,
    parse_skill_markdown,
    resolve_pixel_or_ground,
    segment_body,
    skill_result,
    validate_active_frame,
)
from robots.libero.som import hovering_arm_mask
from rpent.tools import ToolResult, tool

_SKILL_SPEC = parse_skill_markdown(Path(__file__).with_name("SKILL.md"))
_REAR_ANGLES_DEG = (0, -15, 15, -30, 30, -45, 45)
_ESCAPE_ANGLES_DEG = (-60, 60, -90, 90)
_CORRIDOR_CELL_M = 0.01
_CORRIDOR_BLOCKED_CELLS = 18
_FWD_BLOCKED_CELLS = 4


def _patch_body(world: np.ndarray, body_point: list[int]) -> dict[str, Any] | str:
    row, col = body_point
    h, w = world.shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        return "body_point is outside the image"
    mask = np.zeros((h, w), dtype=bool)
    mask[max(0, row - 6) : row + 7, max(0, col - 6) : col + 7] = True
    samples = world[mask & np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)].astype(np.float64)
    if not samples.size:
        return "Selected body_point has no valid depth"
    return {"mask": mask, "samples": samples, "body_xyz": np.median(samples, axis=0), "rim_z": float(np.percentile(samples[:, 2], 90)), "table_z": float(np.percentile(samples[:, 2], 10))}


def _rotate_2d(vec: np.ndarray, deg: float) -> np.ndarray:
    c, s = np.cos(rad := np.deg2rad(deg)), np.sin(rad)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]], dtype=float)


def _forward_obstacles(
    scene_pts: np.ndarray, body_xy: np.ndarray, dir_xy: np.ndarray, goal_xy: np.ndarray,
    body_front_m: float, body_half_perp_m: float, lookahead_m: float, z_floor: float, z_ceil: float,
) -> int:
    if not scene_pts.size or lookahead_m <= 0.01:
        return 0
    raised = scene_pts[(scene_pts[:, 2] > z_floor) & (scene_pts[:, 2] < z_ceil), :2]
    if not raised.size:
        return 0
    rel = raised - body_xy
    along, perp = rel @ dir_xy, np.abs(rel[:, 0] * (-dir_xy[1]) + rel[:, 1] * dir_xy[0])
    blocked = (along > body_front_m) & (along < body_front_m + lookahead_m) & (perp < body_half_perp_m) & (((raised - goal_xy) @ dir_xy) < -0.02)
    return int(len(np.unique(np.floor(raised[blocked] / _CORRIDOR_CELL_M).astype(int), axis=0))) if blocked.any() else 0


def _plan_stroke(
    static_world: np.ndarray, static_exclude: np.ndarray, body: dict[str, Any], goal_xyz: np.ndarray,
    current_quat: Sequence[float] | None, *, force_escape: bool = False, preferred_escape_sign: int | None = None, gripper: Any = PANDA_SPEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, bool]:
    samples, body_xyz, rim_z, table_z = body["samples"], body["body_xyz"], float(body["rim_z"]), float(body["table_z"])
    remaining = goal_xyz[:2] - body_xyz[:2]
    dist = float(np.linalg.norm(remaining))
    u = remaining / max(dist, 1e-6)
    push_z = float(np.clip(rim_z - 0.002, table_z + gripper.pos_tol_fine_m, rim_z + 0.002))
    above_z = max(table_z + gripper.carry_lift_m + 0.05, rim_z + gripper.carry_lift_m)
    fwd_floor, z_floor, z_ceil = table_z + 0.5 * gripper.palm_clearance_z_m, max(table_z + 0.048, push_z + gripper.palm_clearance_z_m + 0.002), table_z + 0.55

    stride = max(1, min(static_world.shape[:2]) // 256)
    sub = static_world[::stride, ::stride, :3]
    rad = max(2, int(round(0.01 * min(sub.shape[:2]))))
    ex_sub = binary_dilation(static_exclude[::stride, ::stride], structure=np.ones((2 * rad + 1, 2 * rad + 1), dtype=bool))
    scene_pts = sub[np.isfinite(sub).all(axis=2) & (np.abs(sub).sum(axis=2) > 0) & (~ex_sub)]
    lookahead = float(min(dist, gripper.carry_hop_m))

    def evaluate(angles: tuple[int, ...], is_escape: bool):
        best = None
        for deg in angles:
            dir_xy = _rotate_2d(u, deg)
            rel_s = samples[:, :2] - body_xyz[:2]
            along_s, perp_s = rel_s @ dir_xy, rel_s @ np.array([-dir_xy[1], dir_xy[0]])
            rear_proj = float(np.percentile(along_s, 20))
            front_proj = float(max(0.02, np.percentile(along_s, 99))) + gripper.finger_engage_m
            half_perp = float(np.clip(0.5 * (np.percentile(perp_s, 95) - np.percentile(perp_s, 5)), 0.025, 0.12))
            c_xy = samples[int(np.square(samples[:, :2] - (body_xyz[:2] + rear_proj * dir_xy)).sum(axis=1).argmin()), :2]
            fwd_obs = _forward_obstacles(scene_pts, body_xyz[:2], dir_xy, goal_xyz[:2], front_proj, half_perp, lookahead, fwd_floor, z_ceil)
            for standoff in (gripper.finger_engage_m, 0.0):
                contact = np.array([c_xy[0], c_xy[1], push_z])
                pre = np.array([c_xy[0] - standoff * dir_xy[0], c_xy[1] - standoff * dir_xy[1], push_z])
                above = np.array([pre[0], pre[1], above_z])
                yaw, overlap = choose_clear_yaw(static_world, [above, pre, contact], current_quat, exclude_mask=static_exclude, z_floor=z_floor, z_ceil=z_ceil, cell_m=_CORRIDOR_CELL_M, gripper=gripper)
                sign_mismatch = int(is_escape and preferred_escape_sign is not None and deg != 0 and int(np.sign(deg)) != preferred_escape_sign)
                score = (overlap >= _CORRIDOR_BLOCKED_CELLS, fwd_obs > _FWD_BLOCKED_CELLS, sign_mismatch, abs(deg), overlap, fwd_obs, -standoff)
                if best is None or score < best[0]:
                    best = (score, above, pre, contact, dir_xy, yaw, overlap, is_escape, fwd_obs)
        return best

    if force_escape and (esc := evaluate(_ESCAPE_ANGLES_DEG, True)) is not None:
        return esc[1:8]
    rear = evaluate(_REAR_ANGLES_DEG, False)
    assert rear is not None
    if (rear[6] >= _CORRIDOR_BLOCKED_CELLS or rear[8] > _FWD_BLOCKED_CELLS) and (esc := evaluate(_ESCAPE_ANGLES_DEG, True)) is not None:
        esc_key = (esc[6] >= _CORRIDOR_BLOCKED_CELLS, esc[8] > _FWD_BLOCKED_CELLS, esc[6], esc[8])
        rear_key = (rear[6] >= _CORRIDOR_BLOCKED_CELLS, rear[8] > _FWD_BLOCKED_CELLS, rear[6], rear[8])
        if esc_key < rear_key:
            return esc[1:8]
    return rear[1:8]


def _project_pixel(world_xyz: np.ndarray, calibration: dict[str, Any], shape: tuple[int, int]) -> list[int] | None:
    ext = np.asarray(calibration["extrinsic_cam2world"], dtype=float)
    cam = ext[:3, :3].T @ (world_xyz - ext[:3, 3])
    if cam[2] <= 0:
        return None
    proj = np.asarray(calibration["intrinsic_K"], dtype=float) @ cam
    col, row = np.rint(proj[:2] / proj[2]).astype(int)
    return [int(row), int(col)] if (0 <= row < shape[0] and 0 <= col < shape[1]) else None


def _refresh_body(
    context: SkillContext, observation: RGBDFrameRef, size: int, prev_xyz: np.ndarray, predicted_xyz: np.ndarray,
    fallback_point: list[int], body_desc: str | None, init_area: int, init_table_z: float, init_rim_z: float,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    rgb, world, cal = context.capture_rgbd(observation.camera, size)
    buf = BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    image_bytes = buf.getvalue()
    if (sam3 := context.sam3_client) is None:
        return None
    pts: list[list[int]] = []
    for xyz in (0.5 * (prev_xyz + predicted_xyz), predicted_xyz, prev_xyz):
        if (px := _project_pixel(xyz, cal, (size, size))) is not None and px not in pts:
            pts.append(px)
    if fallback_point not in pts:
        pts.append(fallback_point)
    candidates = list(pts) + [[r, c] for dr, dc in ((-14, 0), (14, 0), (0, -14), (0, 14)) if 0 <= (r := (pts[0] if pts else fallback_point)[0] + dr) < size and 0 <= (c := (pts[0] if pts else fallback_point)[1] + dc) < size and [r, c] not in pts]
    max_step_jump = max(0.12, float(np.linalg.norm(predicted_xyz[:2] - prev_xyz[:2])) + 0.05)

    def _valid_object(res: dict[str, Any]) -> bool:
        area, rim_z, body_xy = int(res["mask"].sum()), float(res["rim_z"]), res["body_xyz"][:2]
        jump_xy, pred_err = float(np.linalg.norm(body_xy - prev_xyz[:2])), float(np.linalg.norm(body_xy - predicted_xyz[:2]))
        return 0.30 * init_area <= area <= 2.5 * init_area and init_table_z + 0.006 <= rim_z <= init_rim_z + 0.025 and jump_xy <= max_step_jump and min(jump_xy, pred_err) <= 0.11

    for pt in candidates:
        res = segment_body(sam3, context.state, observation, world, point=pt, image_bytes=image_bytes, check_cancelled=context.check_cancelled)
        if isinstance(res, dict) and _valid_object(res):
            return world, res
    if body_desc is not None:
        res = segment_body(sam3, context.state, observation, world, prompt=body_desc, min_score=0.10, image_bytes=image_bytes, check_cancelled=context.check_cancelled)
        if isinstance(res, dict) and _valid_object(res):
            return world, res

    fg = (
        np.isfinite(world).all(axis=2) & (np.abs(world).sum(axis=2) > 0)
        & (world[..., 2] >= init_table_z + 0.005) & (world[..., 2] <= init_rim_z + 0.030)
        & (np.hypot(world[..., 0] - float(predicted_xyz[0]), world[..., 1] - float(predicted_xyz[1])) <= max_step_jump + 0.05)
    )
    if (arm_mask := hovering_arm_mask(world, context.eef_pose()[0], radius_m=context.spec.carry_hop_m)) is not None:
        fg = fg & ~arm_mask
    if fg.any():
        labeled, n_comp = label(fg)
        best_res, best_err = None, float("inf")
        for cid in range(1, n_comp + 1):
            comp_mask = labeled == cid
            if not (0.25 * init_area <= int(comp_mask.sum()) <= 2.8 * init_area) or (cand := extract_mask_body(comp_mask, world)) is None:
                continue
            body_xy, rim_z = cand["body_xyz"][:2], float(cand["rim_z"])
            jump_xy, pred_err = float(np.linalg.norm(body_xy - prev_xyz[:2])), float(np.linalg.norm(body_xy - predicted_xyz[:2]))
            if init_table_z + 0.005 <= rim_z <= init_rim_z + 0.030 and jump_xy <= max_step_jump and min(jump_xy, pred_err) <= 0.12 and pred_err < best_err:
                best_res, best_err = cand, pred_err
        if best_res is not None:
            return world, best_res
    return None


@tool(name="push", exclude=("context",))
def push(
    observation: RGBDFrameRef,
    body_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    goal_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    body: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")] | None = None,
    goal: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")] | None = None,
    max_strokes: Annotated[int, Field(ge=1, le=5)] = 4,
    context: SkillContext,
) -> ToolResult:
    """Push a visible tabletop object to a target region in a closed loop.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        body_point: Visible [row, col] inside the object to push.
        goal_point: Visible [row, col] of the target support location.
        body: Description of the moving object (used with Molmo).
        goal: Description of the destination region (used with Molmo).
        max_strokes: Maximum push-and-recenter cycles (default 4).
    """
    state, primitives, spec = context.state, context.primitives, context.spec
    env = primitives.env
    if isinstance(validated := validate_active_frame(state, env, observation, cameras=None), str):
        return error_result("localize", validated)
    _, world = validated
    image_bytes = state.load_bytes(f"{observation.camera}{'_high' if observation.resolution == 'high' else ''}.png", step=observation.step)
    if context.grounder is not None:
        for role, query, pt_cur in (("body", body, body_point), ("goal", goal, goal_point)):
            if pt_cur is None and query is not None:
                if isinstance(res := resolve_pixel_or_ground(context, observation, world.shape[:2], query=query, point=None, role=role, image_bytes=image_bytes), str):
                    return error_result("localize", res)
                if role == "body":
                    body_point = res
                else:
                    goal_point = res
    if body_point is None or goal_point is None:
        return error_result("localize", "Provide body_point and goal_point" if context.grounder is None else "Provide body/goal or body_point/goal_point")

    gr, gc = goal_point
    h, w = world.shape[:2]
    if not (0 <= gr < h and 0 <= gc < w):
        return error_result("localize", "goal_point is outside the image")
    g_patch = world[max(0, gr - 2) : gr + 3, max(0, gc - 2) : gc + 3].reshape(-1, 3)
    if not (g_valid := g_patch[np.isfinite(g_patch).all(axis=1) & (np.abs(g_patch).sum(axis=1) > 0)]).size:
        return error_result("localize", "goal_point has no valid depth")
    goal_xyz = np.median(g_valid.astype(np.float64), axis=0)

    def _seg_or_patch(pt: list[int] | None, *, prompt: str | None = None) -> dict[str, Any] | str:
        return segment_body(context.sam3_client, state, observation, world, point=pt, prompt=prompt, image_bytes=image_bytes, check_cancelled=context.check_cancelled) if context.sam3_client is not None else _patch_body(world, pt)  # type: ignore[arg-type]

    if isinstance(body_info := _seg_or_patch(body_point), str):
        return error_result("localize", body_info)
    if float(body_info["rim_z"]) - float(body_info["table_z"]) < 0.004:
        table_ref, retried = float(body_info["table_z"]), None
        if context.sam3_client is not None and body is not None:
            retried = _seg_or_patch(None, prompt=body)
        if not (isinstance(retried, dict) and float(retried["rim_z"]) - float(retried["table_z"]) >= 0.004):
            rad = max(6, int(0.025 * min(h, w)))
            r0, r1, c0, c1 = max(0, body_point[0] - rad), min(h, body_point[0] + rad + 1), max(0, body_point[1] - rad), min(w, body_point[1] + rad + 1)
            sub = world[r0:r1, c0:c1]
            elev = np.isfinite(sub).all(axis=2) & (np.abs(sub).sum(axis=2) > 0) & (sub[..., 2] >= table_ref + 0.006)
            if elev.any():
                rr, cc = np.where(elev)
                k = int(np.argmin((r0 + rr - body_point[0]) ** 2 + (c0 + cc - body_point[1]) ** 2))
                retried = _seg_or_patch([int(r0 + rr[k]), int(c0 + cc[k])])
        if isinstance(retried, dict) and float(retried["rim_z"]) - float(retried["table_z"]) >= 0.004:
            body_info = retried
        else:
            return error_result("localize", "Selected body_point is on the flat support surface; confirm [row, col] (row=y, col=x) on the object and retry")

    static_world, static_exclude, initial_table_z = world, body_info["mask"], float(body_info["table_z"])
    if float(goal_xyz[2]) > initial_table_z + 0.010:
        return error_result("localize", f"Selected goal_point is on a raised object/surface (z={goal_xyz[2]:.3f}m vs support surface {initial_table_z:.3f}m); pick a clear flat tabletop pixel next to or in front of the target and retry")
    if (arm_self := hovering_arm_mask(static_world, context.eef_pose()[0], radius_m=spec.carry_hop_m)) is not None:
        static_exclude = static_exclude | arm_self
    finite_static = np.isfinite(static_world).all(axis=2) & (np.abs(static_world).sum(axis=2) > 0)
    ws_min, ws_max = ((wb := np.percentile(static_world[finite_static, :2], [2, 98], axis=0))[0] + 0.02, wb[1] - 0.02) if finite_static.any() else (None, None)

    initial_rim_z, initial_area = float(body_info["rim_z"]), int(body_info["mask"].sum())
    strokes, started, phase, error_msg = [], monotonic(), "approach", None
    primitives.set_gripper(gripper=1.0, steps=8)
    if env.terminated or env.truncated:
        return skill_result(env, "approach", eef_pos=context.eef_pose()[0], strokes=strokes)

    prev_body_xy, prev_was_escape, escape_sign = None, False, None
    for stroke_idx in range(max_strokes):
        if stroke_idx > 0 and monotonic() - started > 165.0:
            break
        body_info["table_z"], body_xyz = initial_table_z, body_info["body_xyz"]
        remaining = goal_xyz[:2] - body_xyz[:2]
        if (dist := float(np.linalg.norm(remaining))) < spec.pos_tol_coarse_m:
            break
        u_dir = remaining / max(dist, 1e-6)
        force_escape = prev_body_xy is not None and not prev_was_escape and float(np.linalg.norm(body_xyz[:2] - prev_body_xy)) < 0.015 and dist >= 0.04
        cur_eef, cur_quat = context.eef_pose()
        assert cur_eef is not None
        above, pre, contact, dir_xy, yaw, overlap, is_escape = _plan_stroke(
            static_world, static_exclude, body_info, goal_xyz, cur_quat,
            force_escape=force_escape, preferred_escape_sign=escape_sign, gripper=spec,
        )
        prev_body_xy, prev_was_escape = body_xyz[:2].copy(), is_escape
        if is_escape:
            if abs(cross_z := float(u_dir[0] * dir_xy[1] - u_dir[1] * dir_xy[0])) > 0.10:
                escape_sign = 1 if cross_z > 0 else -1
        else:
            escape_sign = None
        phase = "approach"
        carry_z = max(float(cur_eef[2]), float(above[2]))
        if carry_hops(primitives, cur_eef, above[:2], carry_z, 1.0, None):
            break
        above_high = [float(above[0]), float(above[1]), carry_z]
        above_res = move_pose_clear(primitives, above_high, yaw, gripper=1.0, tol=0.015, ori_tol=0.12, step_clip=0.025)
        if not (env.terminated or env.truncated) and above_res["final_dist_m"] > 0.025:
            above_res = primitives.move_to(xyz=above_high, gripper=1.0, tol=0.015, step_clip=0.025, max_steps=35).data
        stroke_log: dict[str, Any] = {"stroke": stroke_idx, "escape": is_escape, "overlap": overlap, "above_dist_m": above_res["final_dist_m"]}
        if env.terminated or env.truncated or above_res["final_dist_m"] > 0.035:
            if not (env.terminated or env.truncated):
                error_msg = "Above waypoint stalled before descent"
            strokes.append(stroke_log)
            break
        pre_res = primitives.move_to(xyz=pre.tolist(), gripper=1.0, tol=0.010, step_clip=0.024, max_steps=60).data
        stroke_log["pre_dist_m"] = pre_res["final_dist_m"]
        if env.terminated or env.truncated or pre_res["final_dist_m"] > 0.020:
            if not (env.terminated or env.truncated):
                error_msg = "Descent to pre-contact stalled near obstacle"
            strokes.append(stroke_log)
            break

        phase = "push"
        body_radial = float(np.percentile(np.linalg.norm(body_info["samples"][:, :2] - body_xyz[:2], axis=1), 90))
        push_dist = float(np.clip(2.0 * body_radial, 0.06, spec.carry_hop_m)) if is_escape else min(dist + spec.pos_tol_coarse_m, spec.carry_hop_m)
        push_res = primitives.move_to(xyz=(contact + np.array([dir_xy[0] * push_dist, dir_xy[1] * push_dist, 0.0])).tolist(), gripper=1.0, tol=0.010, step_clip=0.022, max_steps=70).data
        stroke_log.update({"push_dist_m": push_res["final_dist_m"], "stalled": push_res.get("stalled", False)})
        strokes.append(stroke_log)
        if env.terminated or env.truncated:
            break

        cur_eef = np.asarray(push_res["final_eef_pos"], dtype=float)
        predicted = body_xyz.copy()
        if float((pushed_xy := cur_eef[:2] - contact[:2]) @ dir_xy) > 0:
            predicted[:2] += pushed_xy
        retreat_z = max(cur_eef[2] + 0.18, initial_table_z + spec.wrist_clearance_height_m + 0.06)
        if (home_eef := context.home_eef_pose()[0]) is not None and len(home_eef) >= 3:
            retreat_z = min(retreat_z, float(home_eef[2]) + 0.16)
        primitives.move_to(xyz=[float(cur_eef[0]), float(cur_eef[1]), float(retreat_z)], gripper=1.0, tol=0.022, step_clip=0.030, max_steps=50)
        if not (env.terminated or env.truncated):
            retreat_xy = np.array([cur_eef[0] - 0.12 * dir_xy[0], cur_eef[1] - 0.12 * dir_xy[1]], dtype=float)
            if ws_min is not None and ws_max is not None and np.all(ws_max > ws_min):
                retreat_xy = np.clip(retreat_xy, ws_min, ws_max)
            primitives.move_to(xyz=[float(retreat_xy[0]), float(retreat_xy[1]), float(retreat_z)], gripper=1.0, tol=0.022, step_clip=0.030, max_steps=50)
        if env.terminated or env.truncated:
            break
        if context.sam3_client is not None:
            if (refreshed := _refresh_body(context, observation, world.shape[0], body_xyz, predicted, body_point, body, initial_area, initial_table_z, initial_rim_z)) is None:
                if stroke_idx + 1 < max_strokes:
                    error_msg = "Lost visual tracking of body after stroke"
                break
            world, body_info = refreshed
            stroke_log["new_body_xyz"] = body_info["body_xyz"].round(4).tolist()

    final_body = body_info["body_xyz"]
    pixels_out = body_info.get("pixels")
    body_pixel = [int(round(float(np.median(pixels_out[:, 0])))), int(round(float(np.median(pixels_out[:, 1]))))] if pixels_out is not None and len(pixels_out) else None
    extra_push: dict[str, Any] = {
        "body_xyz": final_body.round(4).tolist(), **({"body_pixel": body_pixel} if body_pixel is not None else {}),
        "goal_xyz": goal_xyz.round(4).tolist(), "remaining_xy": (goal_xyz[:2] - final_body[:2]).round(4).tolist(), "strokes": strokes,
    }
    if error_msg and not env.terminated:
        extra_push["next_hint"] = "Inspect returned remaining_xy/strokes or clear blocking obstacles."
    elif not (env.terminated or env.truncated):
        px_note = f" with body_point={body_pixel}" if body_pixel is not None else ""
        extra_push["next_hint"] = f"Re-call push on the latest frame{px_note} (or adjust goal_point) if remaining_xy needs further progress."
    return skill_result(env, phase, error=error_msg, eef_pos=context.eef_pose()[0], **extra_push)


def bind_push(context: SkillContext) -> SkillBinding:
    """Bind the closed-loop push skill to the session's robot tools."""
    return bind_skill_tool(_SKILL_SPEC, push.with_handler(partial(push, context=context)), context)
