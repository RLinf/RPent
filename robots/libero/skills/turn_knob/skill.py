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

"""Closed-loop rotary knob/dial skill with adaptive pedestal-relative grasp."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.rgbd.geometry.articulated import measure_knob_pedestal
from components.tools.rgbd.geometry.clearance import choose_clear_yaw
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.base import (
    SkillBinding,
    SkillContext,
    bind_skill_tool,
    carry_hops,
    move_pose_clear,
    error_result,
    parse_skill_markdown,
    resolve_pixel_or_ground,
    skill_result,
    validate_active_frame,
)
from rpent.tools import ToolResult, tool

_SKILL_SPEC = parse_skill_markdown(Path(__file__).with_name("SKILL.md"))
_PROBE_RAD = 0.30
_STEP_RAD = 0.38
_STOP_MIN_YAW_RAD = 0.08
_MAX_WRIST_SWEEP_RAD = float(np.deg2rad(150.0))


def _achieved_yaw(rot_data: dict[str, Any], requested_rad: float) -> float:
    if "start_yaw" in rot_data and "final_yaw" in rot_data:
        delta = (float(rot_data["final_yaw"]) - float(rot_data["start_yaw"]) + np.pi) % (2.0 * np.pi) - np.pi
        return abs(delta)
    return abs(requested_rad)


@tool(name="turn_knob", exclude=("context",))
def turn_knob(
    observation: RGBDFrameRef,
    knob_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
    *,
    knob: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")] | None = None,
    direction: Literal["auto", "ccw", "cw", "on", "off"] = "auto",
    angle_deg: Annotated[float, Field(ge=15.0, le=180.0)] | None = None,
    context: SkillContext,
) -> ToolResult:
    """Turn a rotary knob or stove dial with compliance probing and closed-loop rotation.

    Args:
        observation: Current calibrated agentview RGB-D frame reference.
        knob_point: Confirmed [row, col] on the knob.
        knob: Optional knob description when Molmo is connected.
        direction: Requested rotation ('auto' probes compliance and reverses if blocked;
            'ccw'/'cw' force direction; 'on'/'off' prefer +yaw/-yaw with stop reversal).
        angle_deg: Optional target angle in degrees (omit to turn closed-loop until stop/success).
    """
    primitives, spec, env = context.primitives, context.spec, context.primitives.env
    checked = validate_active_frame(context.state, env, observation, cameras=None)
    if isinstance(checked, str):
        return error_result("localize", checked)
    _, world = checked
    resolved = resolve_pixel_or_ground(context, observation, world.shape[:2], query=knob, point=knob_point, role="knob")
    if isinstance(resolved, str):
        return error_result("localize", resolved)
    located = measure_knob_pedestal(world, resolved, gripper=spec, min_deck_clearance_m=spec.pos_tol_fine_m)
    if isinstance(located, str):
        return error_result("localize", located)
    knob_xyz, grasp_z, bar_yaw, knob_height = located

    above = [float(knob_xyz[0]), float(knob_xyz[1]), float(knob_xyz[2]) + spec.carry_lift_m]
    grasp = [float(knob_xyz[0]), float(knob_xyz[1]), grasp_z]
    cur_eef, cur_quat = context.eef_pose()
    assert cur_eef is not None
    yaw = bar_yaw if bar_yaw is not None else choose_clear_yaw(
        world, [above, grasp], cur_quat, z_floor=grasp_z + spec.palm_clearance_z_m,
        z_ceil=float(knob_xyz[2]) + 0.40, cell_m=0.01, gripper=spec,
    )[0]

    moves: list[dict[str, Any]] = []
    phase = "approach"
    knob_out = knob_xyz.round(4).tolist()

    def _fail(msg: str | None = None, **extra: Any) -> ToolResult:
        return skill_result(
            env, phase, error=msg, moves=moves, knob_xyz=knob_out,
            knob_height_m=round(knob_height, 4), grasp_z=round(grasp_z, 4), **extra,
        )

    if carry_hops(primitives, cur_eef, above[:2], max(float(cur_eef[2]), above[2] + 0.02), -1.0, moves, hop_m=spec.carry_hop_m):
        return skill_result(env, phase, moves=moves, knob_xyz=knob_out)

    orient_res = move_pose_clear(primitives, above, yaw, gripper=-1.0, tol=0.012, ori_tol=spec.ori_tol_rad, step_clip=0.022)
    moves.append({"stage": "orient", **orient_res})
    if env.terminated or env.truncated or float(orient_res.get("final_dist_m", 0.0)) > 0.030:
        return skill_result(env, phase, moves=moves, knob_xyz=knob_out) if (env.terminated or env.truncated) else _fail("Could not orient above knob")

    descend_res = primitives.move_to(xyz=grasp, gripper=-1.0, tol=spec.pos_tol_fine_m, step_clip=spec.step_clip_fine_m, max_steps=70).data
    moves.append({"stage": "descend", **descend_res})
    if env.terminated or env.truncated or float(descend_res.get("final_dist_m", 0.0)) > 0.025:
        return skill_result(env, phase, moves=moves, knob_xyz=knob_out) if (env.terminated or env.truncated) else _fail("Could not descend cleanly onto knob")

    phase = "grasp"
    primitives.set_gripper(gripper=1.0, steps=12)
    if env.terminated or env.truncated:
        return skill_result(env, phase, moves=moves, knob_xyz=knob_out)
    aperture = context.gripper_aperture()
    if aperture is not None and aperture < 0.003:
        primitives.release(max_steps=8)
        return _fail("Gripper closed on empty air without grasping knob", aperture_m=round(aperture, 4))

    phase = "turn"
    sign = (1.0 if direction == "ccw" else -1.0) if direction in ("ccw", "cw") else (-1.0 if direction == "off" else 1.0)
    allow_reverse = direction not in ("ccw", "cw")
    target_rad = float(np.deg2rad(angle_deg)) if angle_deg is not None else _MAX_WRIST_SWEEP_RAD
    total_achieved, first_step = 0.0, True
    while not (env.terminated or env.truncated):
        remaining = target_rad - total_achieved
        if remaining <= 0.05 or total_achieved >= _MAX_WRIST_SWEEP_RAD:
            break
        req_delta = sign * min(_PROBE_RAD if first_step else _STEP_RAD, remaining)
        rot_res = primitives.rotate_wrist(delta_yaw=req_delta, gripper=1.0, max_steps=75, step_clip=0.15).data
        moves.append({"stage": "rotate", **rot_res})
        achieved = _achieved_yaw(rot_res, req_delta)
        if env.terminated or env.truncated:
            total_achieved += achieved
            break
        if first_step and allow_reverse and achieved < _STOP_MIN_YAW_RAD:
            sign, first_step = -sign, False
            continue
        first_step = False
        total_achieved += achieved
        if achieved < _STOP_MIN_YAW_RAD:
            break

    if not (env.terminated or env.truncated):
        phase = "release"
        primitives.release(max_steps=15)
        primitives.move_to(xyz=above, gripper=-1.0, tol=spec.pos_tol_coarse_m, step_clip=spec.step_clip_fast_m, max_steps=40)

    return skill_result(
        env, phase, moves=moves, knob_xyz=knob_out, knob_height_m=round(knob_height, 4),
        grasp_z=round(grasp_z, 4), direction=direction, achieved_deg=round(float(np.rad2deg(total_achieved)), 1),
    )


def bind_turn_knob(context: SkillContext) -> SkillBinding:
    """Bind the rotary knob skill to the session's robot tools."""
    return bind_skill_tool(_SKILL_SPEC, turn_knob.with_handler(partial(turn_knob, context=context)), context)
