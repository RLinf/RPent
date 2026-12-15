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

"""Closed-loop articulated hinged door open/close skill using RGB-D arc estimation."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.rgbd.geometry.articulated import (
    fit_hinged_door_plane,
    measure_hinged_door_geometry,
    measure_hinged_handle_grasp,
)
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.base import (
    SkillBinding,
    SkillContext,
    bind_skill_tool,
    carry_hops,
    is_top_down,
    move_pose_clear,
    top_down_quat,
    error_result,
    parse_skill_markdown,
    resolve_pixel_or_ground,
    skill_result,
    validate_active_frame,
)
from rpent.tools import ToolResult, tool

_SKILL_SPEC = parse_skill_markdown(Path(__file__).with_name("SKILL.md"))

_ARC_STEP_DEG = 22.0
_MAX_OPEN_SWEEP_DEG = 135.0
_MAX_CLOSE_SWEEP_DEG = 110.0
_STALL_DISP_M = 0.010


def _rotate_xy_about(xy: np.ndarray, pivot_xy: np.ndarray, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = xy[0] - pivot_xy[0], xy[1] - pivot_xy[1]
    return np.array([pivot_xy[0] + c * dx - s * dy, pivot_xy[1] + s * dx + c * dy], dtype=float)


def _door_payload(
    env: Any, phase: str, radius_m: float, moves: list[dict[str, Any]], *, error: str | None = None, **extra: Any
) -> ToolResult:
    return skill_result(env, phase, error=error, moves=moves, radius_m=round(float(radius_m), 4), **extra)


def _sweep_door_arc(
    context: SkillContext,
    anchor_xy: np.ndarray,
    pivot_xy: np.ndarray,
    z: float,
    target_deg: float,
    swing_sign: float,
    cur_eef: np.ndarray,
    moves: list[dict[str, Any]],
    *,
    stage: str,
    tol: float,
    allow_stall_stop: bool,
) -> float:
    primitives, env = context.primitives, context.primitives.env
    n_steps = max(1, int(np.ceil(target_deg / _ARC_STEP_DEG)))
    sweep_rad = swing_sign * float(np.deg2rad(target_deg))
    eef_now, _ = context.eef_pose()
    prev_pos = eef_now if eef_now is not None else cur_eef.copy()
    final_theta = 0.0
    for idx in range(1, n_steps + 1):
        if env.terminated or env.truncated:
            break
        theta = (idx / n_steps) * sweep_rad
        wp_xy = _rotate_xy_about(anchor_xy, pivot_xy, theta)
        res = primitives.move_to(
            xyz=[float(wp_xy[0]), float(wp_xy[1]), float(z)],
            gripper=1.0, tol=tol, step_clip=0.022, max_steps=80,
        ).data
        moves.append({"stage": stage, **res})
        final_theta = theta
        cur_pos = np.asarray(res.get("final_eef_pos", prev_pos), dtype=float)
        disp = float(np.linalg.norm(cur_pos - prev_pos))
        prev_pos = cur_pos
        if env.terminated or env.truncated or (allow_stall_stop and idx > 1 and disp < _STALL_DISP_M):
            break
    return final_theta


def _open_hinged_door(
    context: SkillContext,
    handle_xyz: np.ndarray,
    cam_normal: np.ndarray,
    geom: dict[str, Any],
    cur_eef: np.ndarray,
    sweep_deg: float | None,
    moves: list[dict[str, Any]],
) -> ToolResult:
    primitives, spec, env = context.primitives, context.spec, context.primitives.env
    hinge_dir, radius_m, swing_sign = geom["hinge_dir"], float(geom["radius_m"]), float(geom["swing_sign"])
    hinge_out = np.round(hinge_dir, 3).tolist()
    h_out = handle_xyz.round(4).tolist()
    up = np.array([0.0, 0.0, 1.0])

    grasp_z, _, yaw_grasp = measure_hinged_handle_grasp(geom, handle_xyz, cam_normal, gripper=spec)
    pivot_xy = handle_xyz[:2] + geom["pivot_depth"] * cam_normal[:2] + radius_m * hinge_dir[:2]
    grasp = np.array([handle_xyz[0], handle_xyz[1], grasp_z], dtype=float) + 0.004 * cam_normal
    ready = grasp + spec.carry_lift_m * up

    phase = "approach"
    if carry_hops(primitives, cur_eef, ready[:2], max(float(cur_eef[2]), float(ready[2])), -1.0, moves, hop_m=spec.carry_hop_m):
        return _door_payload(env, phase, radius_m, moves, hinge_dir=hinge_out)

    orient_res = move_pose_clear(
        primitives, ready.tolist(), yaw_grasp, gripper=-1.0, tol=0.012, ori_tol=spec.ori_tol_rad, step_clip=spec.step_clip_fast_m, max_steps=90,
    )
    moves.append({"stage": "orient", **orient_res})
    if env.terminated or env.truncated or float(orient_res.get("final_dist_m", 0.0)) > 0.035:
        err = None if (env.terminated or env.truncated) else "Could not orient cleanly above door handle"
        return _door_payload(env, phase, radius_m, moves, action="open", hinge_dir=hinge_out, handle_xyz=h_out, error=err)

    contact_res = primitives.move_to(xyz=grasp.tolist(), gripper=-1.0, tol=spec.pos_tol_fine_m, step_clip=0.015, max_steps=75).data
    moves.append({"stage": "contact", **contact_res})
    if env.terminated or env.truncated or float(contact_res.get("final_dist_m", 0.0)) > 0.030:
        err = None if (env.terminated or env.truncated) else "Could not reach door handle grasp pose"
        return _door_payload(env, phase, radius_m, moves, action="open", hinge_dir=hinge_out, handle_xyz=h_out, error=err)

    phase = "grasp"
    primitives.set_gripper(gripper=1.0, steps=15)
    if env.terminated or env.truncated:
        return _door_payload(env, phase, radius_m, moves, hinge_dir=hinge_out)
    aperture = context.gripper_aperture()
    if aperture is not None and aperture < 0.003:
        primitives.release(max_steps=8)
        return _door_payload(
            env, phase, radius_m, moves, action="open", hinge_dir=hinge_out, handle_xyz=h_out,
            aperture_m=round(aperture, 4), error="Gripper closed on empty air without grasping door handle",
        )

    phase = "sweep"
    final_theta = _sweep_door_arc(
        context, grasp[:2], pivot_xy, float(grasp[2]), sweep_deg or _MAX_OPEN_SWEEP_DEG, swing_sign, cur_eef, moves,
        stage="arc", tol=0.020, allow_stall_stop=sweep_deg is None,
    )
    if not (env.terminated or env.truncated):
        phase = "release"
        primitives.release(max_steps=12)
        end_xy = _rotate_xy_about(grasp[:2], pivot_xy, final_theta)
        out_dir = _rotate_xy_about(cam_normal[:2], np.zeros(2), final_theta)
        out_xy = end_xy + 0.06 * out_dir
        primitives.move_to(xyz=[float(out_xy[0]), float(out_xy[1]), float(grasp[2]) + spec.carry_lift_m], gripper=-1.0, tol=0.020, step_clip=spec.step_clip_fast_m, max_steps=40)
    return _door_payload(env, phase, radius_m, moves, action="open", hinge_dir=hinge_out, handle_xyz=h_out, sweep_deg=round(float(np.rad2deg(abs(final_theta))), 1))


def _close_hinged_door(
    context: SkillContext,
    handle_xyz: np.ndarray,
    geom: dict[str, Any],
    cur_eef: np.ndarray,
    sweep_deg: float | None,
    moves: list[dict[str, Any]],
) -> ToolResult:
    primitives, spec, env = context.primitives, context.spec, context.primitives.env
    hinge_dir, radius_m, swing_sign, close_dir = geom["hinge_dir"], float(geom["radius_m"]), float(geom["swing_sign"]), geom["close_dir"]
    hinge_out, h_out = np.round(hinge_dir, 3).tolist(), handle_xyz.round(4).tolist()

    pivot_xy = handle_xyz[:2] + radius_m * hinge_dir[:2]
    shift_out = max(0.0, float(geom.get("free_ext", 0.0)) - spec.finger_length_m)
    outer_xy = handle_xyz[:2] - shift_out * hinge_dir[:2] - (spec.palm_half_width_m + 0.015) * close_dir[:2]
    push_z = float(min(geom["door_mid_z"], geom["door_top_z"] - spec.finger_length_m))
    ready_z = max(float(cur_eef[2]), float(geom["door_top_z"]) + spec.carry_lift_m)

    phase = "approach"
    primitives.set_gripper(gripper=1.0, steps=8)
    if carry_hops(primitives, cur_eef, outer_xy, ready_z, 1.0, moves, hop_m=spec.carry_hop_m):
        return _door_payload(env, phase, radius_m, moves, hinge_dir=hinge_out)

    ready_res = move_pose_clear(
        primitives, [float(outer_xy[0]), float(outer_xy[1]), ready_z], float(np.arctan2(close_dir[1], close_dir[0])),
        gripper=1.0, tol=0.015, ori_tol=0.12, step_clip=0.022,
    )
    moves.append({"stage": "ready", **ready_res})
    lower_res: dict[str, Any] = {}
    if not (env.terminated or env.truncated):
        lower_res = primitives.move_to(xyz=[float(outer_xy[0]), float(outer_xy[1]), push_z], gripper=1.0, tol=0.012, step_clip=0.020, max_steps=70).data
        moves.append({"stage": "lower", **lower_res})
    if not (env.terminated or env.truncated) and (ready_res.get("final_dist_m", 0.0) > 0.045 or lower_res.get("final_dist_m", 0.0) > 0.045):
        return _door_payload(env, phase, radius_m, moves, action="close", hinge_dir=hinge_out, error="Could not reach door close approach pose", handle_xyz=h_out)

    phase = "sweep"
    final_theta = _sweep_door_arc(
        context, outer_xy, pivot_xy, push_z, sweep_deg or _MAX_CLOSE_SWEEP_DEG, swing_sign, cur_eef, moves,
        stage="arc_push", tol=spec.pos_tol_coarse_m, allow_stall_stop=sweep_deg is None,
    )
    if not (env.terminated or env.truncated):
        phase = "release"
        primitives.release(max_steps=12)
        cur_p_opt, _ = context.eef_pose()
        cur_p = cur_p_opt if cur_p_opt is not None else cur_eef
        away = cur_p[:2] - 0.06 * close_dir[:2]
        primitives.move_to(xyz=[float(away[0]), float(away[1]), ready_z], gripper=-1.0, tol=0.020, step_clip=spec.step_clip_fast_m, max_steps=40)
    return _door_payload(env, phase, radius_m, moves, action="close", hinge_dir=hinge_out, handle_xyz=h_out, sweep_deg=round(float(np.rad2deg(abs(final_theta))), 1))


@tool(name="hinged_door", exclude=("context",))
def hinged_door(
    observation: RGBDFrameRef,
    action: Literal["open", "close"] = "open",
    handle_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    door_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    target: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")] | None = None,
    hinge_side: Literal["left", "right"] | None = None,
    sweep_deg: Annotated[float, Field(ge=15.0, le=120.0)] | None = None,
    context: SkillContext,
) -> ToolResult:
    """Open or close a side-hinged door using measured RGB-D door radius and arc sweep.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        action: 'open' grasps the handle and pulls along an outward arc; 'close' pushes the door shut.
        handle_point: Confirmed [row, col] on the handle or outer door edge.
        door_point: Optional [row, col] on the flat door face toward the hinge.
        target: Optional door handle/edge description when Molmo is connected.
        hinge_side: Optional hinge side hint ('left' or 'right' from agentview).
        sweep_deg: Optional maximum arc angle in degrees (omit for closed-loop stop).
    """
    primitives, env = context.primitives, context.primitives.env
    checked = validate_active_frame(context.state, env, observation, cameras=None)
    if isinstance(checked, str):
        return error_result("localize", checked)
    _, world = checked
    resolved = resolve_pixel_or_ground(context, observation, world.shape[:2], query=target, point=handle_point, role="handle")
    if isinstance(resolved, str):
        return error_result("localize", resolved)
    cur_eef, _ = context.eef_pose()
    assert cur_eef is not None
    cam_pos = context.camera_pos(observation.camera, fallback=cur_eef)
    fit = fit_hinged_door_plane(world, resolved, door_point, cam_pos, require_protrusion=(action == "open"), gripper=context.spec)
    if fit is None:
        return error_result("localize", "Could not fit hinged door plane at handle_point; select a clear pixel on the door handle/edge.")
    handle_xyz, cam_normal, door_xyz = fit
    geom = measure_hinged_door_geometry(world, handle_xyz, cam_normal, door_xyz, action, hinge_side)
    moves: list[dict[str, Any]] = []
    if action == "open":
        return _open_hinged_door(context, handle_xyz, cam_normal, geom, cur_eef, sweep_deg, moves)
    return _close_hinged_door(context, handle_xyz, geom, cur_eef, sweep_deg, moves)


def bind_hinged_door(context: SkillContext) -> SkillBinding:
    """Bind the hinged door skill to the session's robot tools."""
    return bind_skill_tool(_SKILL_SPEC, hinged_door.with_handler(partial(hinged_door, context=context)), context)
