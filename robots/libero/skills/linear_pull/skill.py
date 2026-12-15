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

"""Linear sliding drawer/panel pull and close skills using RGB-D front geometry."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.tools.rgbd.geometry.articulated import (
    fit_vertical_plane,
    front_band_shifts,
    low_handle_grasp_pose,
    measure_pull_geometry,
    nearby_handle_front,
)
from components.tools.rgbd.geometry.clearance import overhead_obstacle_cells
from components.tools.rgbd.geometry.common import PullGeometry, finite_points, world_patch
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.base import (
    SkillBinding,
    SkillContext,
    bind_skill_tool,
    carry_hops,
    error_result,
    is_top_down,
    move_pose_clear,
    parse_skill_markdown,
    resolve_pixel_or_ground,
    skill_result,
    top_down_quat,
    validate_active_frame,
)
from robots.libero.tools import LiberoPrimitives
from rpent.tools import ToolResult, tool

if TYPE_CHECKING:
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from rpent.session import EnvState

_SKILL_SPEC = parse_skill_markdown(Path(__file__).with_name("SKILL.md"))


def _linear_stops(first_stop_m: float, step_m: float, max_reach_m: float, travel_m: float | None) -> tuple[float, ...]:
    """Build an incremental closed-loop travel schedule bounded by arm reach."""
    if travel_m is not None:
        return (first_stop_m, travel_m) if travel_m > first_stop_m + 0.015 else (travel_m,)
    stops, cur = [round(first_stop_m, 4)], first_stop_m
    while cur + 1e-6 < max_reach_m:
        cur = min(cur + step_m, max_reach_m)
        stops.append(round(cur, 4))
    return tuple(stops)


class LinearPullSkill:
    """Execute bounded straight pull and close actions using a calibrated camera."""

    def __init__(
        self,
        state: EnvState,
        primitives: LiberoPrimitives,
        *,
        grounder: VisualGrounder | None = None,
        robot_spec: Any = None,
        context: SkillContext | None = None,
    ) -> None:
        self._state = state
        self._primitives = primitives
        self._grounder = grounder
        self._context = context or SkillContext(state=state, primitives=primitives, grounder=grounder, robot_spec=robot_spec)
        self._spec = self._context.spec

    def _current_world(self, observation: RGBDFrameRef) -> np.ndarray | ToolResult:
        checked = validate_active_frame(self._state, self._primitives.env, observation, cameras=None)
        return error_result("localize", checked) if isinstance(checked, str) else checked[1]

    @tool(name="pull")
    def pull(
        self,
        observation: RGBDFrameRef,
        handle: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")] | None = None,
        handle_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        face_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        travel_m: Annotated[float, Field(ge=0.04, le=0.35)] | None = None,
    ) -> ToolResult:
        """Pull a visible drawer/panel outward along its measured surface normal.

        Args:
            observation: Current calibrated RGB-D frame reference.
            handle: Describe the handle when using Molmo.
            handle_point: Confirmed [row, col] on the visible handle.
            face_point: Optional [row, col] on the flat front face beside the handle.
            travel_m: Optional pull distance upper bound in metres (omit for closed-loop stop).
        """
        world = self._current_world(observation)
        if isinstance(world, ToolResult):
            return world
        resolved = resolve_pixel_or_ground(self._context, observation, world.shape[:2], query=handle, point=handle_point, role="handle")
        if isinstance(resolved, str):
            return error_result("localize", resolved)
        result = self._pull_from_pixels(world, resolved, face_point, travel_m, camera=observation.camera)
        result.data["handle_point"] = resolved
        return result

    def _resolve_pull_geometry(
        self, world: np.ndarray, handle_point: list[int], face_point: list[int] | None
    ) -> tuple[list[int] | None, PullGeometry | None, str | None]:
        h, w = world.shape[:2]
        stride = max(1, min(h, w) // 64)
        neighbors = [
            [handle_point[0] + dr, handle_point[1] + dc]
            for dr in (-stride, 0, stride)
            for dc in (-stride, 0, stride)
            if (dr or dc) and 0 <= handle_point[0] + dr < h and 0 <= handle_point[1] + dc < w
        ]
        try:
            geom = measure_pull_geometry(world, handle_point, face_point, gripper=self._spec)
        except ValueError as exc:
            if face_point is None and (nearby := nearby_handle_front(world, handle_point, gripper=self._spec)) is not None:
                return nearby[0], nearby[1], None
            if face_point is not None:
                for cand in neighbors:
                    try:
                        return cand, measure_pull_geometry(world, cand, face_point, gripper=self._spec), None
                    except ValueError:
                        continue
            return None, None, str(exc)

        if geom.protrusion >= 0.018:
            return None, geom, None
        best: tuple[list[int], PullGeometry] | None = None
        for cand in neighbors:
            try:
                other = measure_pull_geometry(world, cand, face_point, gripper=self._spec)
            except ValueError:
                continue
            if (
                float(other.axis @ geom.axis) > 0.985
                and abs(float((other.surface - geom.surface) @ geom.axis)) < 0.008
                and abs(float(other.handle[2] - geom.handle[2])) < 0.012
                and (best is None or other.protrusion > best[1].protrusion)
            ):
                best = (cand, other)
        if best is not None and best[1].protrusion > geom.protrusion + 0.004:
            return best[0], best[1], None
        return None, geom, None

    def _pull_from_pixels(
        self, world: np.ndarray, handle_point: list[int], face_point: list[int] | None, travel_m: float | None, *, camera: str = "agentview"
    ) -> ToolResult:
        refined, geometry, err = self._resolve_pull_geometry(world, handle_point, face_point)
        if err is not None or geometry is None:
            return error_result("localize", err or "Could not measure pull geometry")
        result = self._pull(
            geometry, travel_m, low_handle_grasp_pose(world, geometry), front_band_shifts(world, geometry, 0.0),
            camera=camera, map_size=world.shape[0],
        )
        if refined is not None:
            result.data["refined_handle_point"] = refined
        return result

    def _pull_approach(
        self, ready: np.ndarray, rotation: Rotation, waypoints: tuple[tuple[str, np.ndarray, float], ...],
        moves: list[dict[str, Any]], *, orientation_stage: str = "orient",
    ) -> tuple[str | None, str, np.ndarray]:
        prims, env = self._primitives, self._primitives.env
        move = prims.move_pose(xyz=ready.tolist(), target_quat=rotation.as_quat().tolist(), gripper=-1, tol=0.008, ori_tol=0.08, step_clip=0.025, max_steps=100).data
        moves.append({"stage": orientation_stage, **move})
        if env.terminated or env.truncated:
            return None, orientation_stage, ready
        if move["final_dist_m"] > 0.012 or move["final_rotation_error_rad"] > 0.10:
            return "Wrist orientation did not converge", orientation_stage, ready
        for idx, (stage_name, target, tolerance) in enumerate(waypoints):
            clip = 0.009 if idx + 1 == len(waypoints) else 0.015
            move = prims.move_to(xyz=target.tolist(), gripper=-1, tol=0.006, step_clip=clip, max_steps=80).data
            moves.append({"stage": stage_name, **move})
            if env.terminated or env.truncated:
                return None, stage_name, target
            observed = Rotation.from_quat(env.raw_obs()["robot0_eef_quat"])
            if move["final_dist_m"] > tolerance:
                return f"Translation did not converge during {stage_name}", stage_name, target
            if (rotation * observed.inv()).magnitude() > 0.20:
                return f"Wrist orientation drifted during {stage_name}", stage_name, target
        return None, waypoints[-1][0], waypoints[-1][1]

    def _retract_after_pull(self, axis: np.ndarray, up: np.ndarray) -> None:
        prims, env = self._primitives, self._primitives.env
        if env.terminated or env.truncated or not hasattr(prims, "move_pose") or is_top_down(env.raw_obs().get("robot0_eef_quat")):
            return
        cur_eef_opt, _ = self._context.eef_pose()
        assert cur_eef_opt is not None
        clear_xyz = cur_eef_opt + self._spec.palm_half_width_m * axis + self._spec.carry_lift_m * up
        prims.move_to(xyz=clear_xyz.tolist(), gripper=-1, tol=self._spec.pos_tol_coarse_m, step_clip=self._spec.step_clip_fast_m, max_steps=45)
        home_pos, home_quat = self._context.home_eef_pose()
        if not (env.terminated or env.truncated):
            if home_quat is not None and is_top_down(home_quat):
                prims.move_pose(xyz=clear_xyz.tolist(), target_quat=list(home_quat), gripper=-1, tol=self._spec.pos_tol_coarse_m, ori_tol=self._spec.ori_tol_rad, step_clip=self._spec.step_clip_fast_m, max_steps=100)
            else:
                move_pose_clear(prims, clear_xyz.tolist(), 0.0, gripper=-1, tol=self._spec.pos_tol_coarse_m, ori_tol=self._spec.ori_tol_rad, step_clip=self._spec.step_clip_fast_m, max_steps=80)
        if home_pos is not None and not (env.terminated or env.truncated):
            cur_after = np.asarray(env.raw_obs().get("robot0_eef_pos", clear_xyz), dtype=float)
            retreat_z = max(float(clear_xyz[2]), float(home_pos[2]))
            if not carry_hops(prims, cur_after, np.asarray(home_pos[:2], dtype=float), retreat_z, -1.0, None) and not (env.terminated or env.truncated):
                prims.move_to(xyz=[float(home_pos[0]), float(home_pos[1]), retreat_z], gripper=-1, tol=self._spec.pos_tol_coarse_m, step_clip=self._spec.step_clip_fast_m, max_steps=60)

    def _pull(
        self, geometry: PullGeometry, travel_m: float | None, low_grasp: tuple[np.ndarray, Rotation] | None,
        front_bands: dict[float, float], *, camera: str = "agentview", map_size: int = 512,
    ) -> ToolResult:
        prims, env, axis, up = self._primitives, self._primitives.env, geometry.axis, np.array([0.0, 0.0, 1.0])
        lateral = np.cross(axis, up)
        cur_rot = Rotation.from_quat(env.raw_obs()["robot0_eef_quat"])
        rotation = min(
            [Rotation.from_matrix(np.column_stack((s * lateral, s * up, -axis))) for s in (1, -1)],
            key=lambda pose: (pose * cur_rot.inv()).magnitude(),
        )
        grasp = geometry.handle - min(self._spec.finger_engage_m + 0.006, geometry.protrusion * 0.55) * axis
        pregrasp = geometry.handle + self._spec.palm_half_width_m * axis
        ready = geometry.handle + (self._spec.palm_half_width_m + 0.04) * axis + (self._spec.carry_lift_m + 0.04) * up
        lowered = ready - (self._spec.carry_lift_m + 0.04) * up
        if low_grasp is not None:
            grasp, rotation = low_grasp
            ready = grasp + 0.10 * axis + 0.12 * up
        moves, phase, stage, target, travel_confirmed = [], "approach", "clearance", ready, 0.0

        def outcome(error: str | None = None, **details: float) -> ToolResult:
            rec = {"recovery": {"target_xyz": target.tolist(), "target_quat": rotation.as_quat().tolist(), "gripper_command": -1 if phase in ("approach", "release") else 1, "observed_travel_m": travel_confirmed}} if (error or phase == "release") and not (env.terminated or env.truncated) else {}
            return skill_result(env, phase, error=error, moves=moves, eef_pos=self._context.eef_pose()[0], stage=stage, handle_xyz=geometry.handle.tolist(), pull_axis=axis.tolist(), **details, **rec)

        if low_grasp is not None:
            side_wps = (("side_align", grasp + 0.032 * axis + 0.035 * up, 0.012), ("side_contact", grasp, 0.012))
            error, stage, target = self._pull_approach(ready, rotation, side_wps, moves, orientation_stage="side_orient")
            if error and stage == "side_orient":
                ready = ready + 0.055 * up
                error, stage, target = self._pull_approach(ready, rotation, side_wps, moves, orientation_stage="raised_side_orient")
        else:
            error, stage, target = self._pull_approach(ready, rotation, (("lower", lowered, 0.008), ("pregrasp", pregrasp, 0.008), ("contact", grasp, 0.008)), moves)
        if error and stage == "lower" and moves[-1]["final_dist_m"] > 0.025:
            stage = "retreat"
            target = np.asarray(env.raw_obs()["robot0_eef_pos"]).copy()
            target[2] = ready[2]
            move = prims.move_to(xyz=target.tolist(), gripper=-1, tol=0.012, step_clip=0.010, max_steps=80).data
            moves.append({"stage": stage, **move})
            if env.terminated or env.truncated:
                return outcome()
            if move["final_dist_m"] > 0.015:
                return outcome("Could not retreat to the clearance height")
            rotation = Rotation.from_rotvec(np.deg2rad(15) * lateral) * rotation * Rotation.from_euler("z", np.pi)
            stage, target = "reorient", ready
            observed = Rotation.from_quat(env.raw_obs()["robot0_eef_quat"])
            half = Rotation.from_rotvec((rotation * observed.inv()).as_rotvec() * 0.5)
            move = prims.move_pose(xyz=ready.tolist(), target_quat=(half * observed).as_quat().tolist(), gripper=-1, tol=0.008, ori_tol=0.10, max_steps=120).data
            moves.append({"stage": stage, **move})
            if env.terminated or env.truncated:
                return outcome()
            if move["final_dist_m"] > 0.012 or move["final_rotation_error_rad"] > 0.15:
                return outcome("Intermediate wrist orientation did not converge")
            grasp = geometry.handle - min(0.006, geometry.protrusion * 0.25) * axis + 0.005 * up
            error, stage, target = self._pull_approach(ready, rotation, (("tilted_align", grasp + 0.032 * axis + 0.035 * up, 0.012), ("tilted_contact", grasp, 0.016)), moves, orientation_stage="tilted_orient")
        if env.terminated or env.truncated:
            return outcome()
        if error:
            return outcome(error)

        phase, stage = "grasp", "close"
        prims.set_gripper(gripper=1, steps=15)
        if env.terminated or env.truncated:
            return outcome()
        min_ap, max_ap = max(0.004, 0.075 * self._spec.gripper_max_open_m), 0.75 * self._spec.gripper_max_open_m
        if (aperture := self._context.gripper_aperture()) is not None and not min_ap <= aperture <= max_ap:
            return outcome("Finger separation does not indicate a held handle", aperture_m=aperture)

        phase, stage = "pull", "translate"
        stops, recovered_stall = _linear_stops(0.045, 0.06, self._spec.max_linear_reach_m, travel_m), False
        for step_idx, travel in enumerate(stops):
            move = prims.move_to(xyz=(grasp + travel * axis).tolist(), gripper=1, tol=self._spec.pos_tol_fine_m + 0.002, step_clip=self._spec.step_clip_fine_m, max_steps=90).data
            moves.append({"stage": stage, **move})
            if env.terminated or env.truncated:
                return outcome()
            aperture = self._context.gripper_aperture()
            if move["final_dist_m"] > 0.012 or (aperture is not None and aperture < min_ap):
                if travel_m is None and step_idx > 0 and travel_confirmed >= 0.035 and (aperture is None or aperture >= min_ap):
                    break
                if step_idx == 0 and not recovered_stall and move["final_dist_m"] > 0.012 and (aperture is None or aperture >= min_ap):
                    recovered_stall = True
                    prims.release(max_steps=10)
                    if env.terminated or env.truncated:
                        return outcome()
                    grasp = grasp + 0.008 * axis
                    moves.append({"stage": "recenter", **prims.move_to(xyz=grasp.tolist(), gripper=-1, tol=self._spec.pos_tol_fine_m, step_clip=self._spec.step_clip_fine_m, max_steps=50).data})
                    if env.terminated or env.truncated:
                        return outcome()
                    prims.set_gripper(gripper=1, steps=15)
                    if env.terminated or env.truncated:
                        return outcome()
                    aperture = self._context.gripper_aperture()
                    if aperture is None or aperture >= min_ap:
                        move = prims.move_to(xyz=(grasp + travel * axis).tolist(), gripper=1, tol=self._spec.pos_tol_fine_m + 0.002, step_clip=self._spec.step_clip_fine_m, max_steps=90).data
                        moves.append({"stage": stage, **move})
                        if env.terminated or env.truncated:
                            return outcome()
                        aperture = float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())
                if move["final_dist_m"] > 0.012 or (aperture is not None and aperture < min_ap):
                    return outcome("Grip lost or pull stalled", target_travel_m=float(travel), aperture_m=aperture, final_dist_m=float(move["final_dist_m"]))
            achieved_m = float((np.asarray(move["final_eef_pos"]) - grasp) @ axis)
            if (measured_disp := self._front_displacement(geometry, achieved_m, front_bands, camera=camera, map_size=map_size)) is None:
                if travel_m is None and step_idx > 0:
                    break
                return outcome("Depth does not confirm that the front moved with the grip", travel_m=float(travel))
            if travel_m is None and step_idx > 0 and measured_disp - travel_confirmed < 0.010:
                travel_confirmed = measured_disp
                break
            travel_confirmed = measured_disp

        phase, stage = "release", "open"
        prims.release(max_steps=15)
        self._retract_after_pull(axis, up)
        return outcome(travel_m=travel_m, observed_travel_m=travel_confirmed)

    def _front_displacement(
        self, geometry: PullGeometry, achieved_m: float, front_bands: dict[float, float], *, camera: str = "agentview", map_size: int = 512
    ) -> float | None:
        world, calibration = self._primitives.camera_world_map(camera, map_size)
        measured = front_band_shifts(world, geometry, achieved_m)
        shifts = [s - front_bands[lvl] for lvl, s in measured.items() if lvl in front_bands and s - front_bands[lvl] >= 0.012]
        if len(shifts) == 2:
            return float(np.mean(shifts)) if abs(shifts[0] - shifts[1]) <= 0.008 else None
        if len(front_bands) == 2 and not shifts:
            return None
        ext = np.asarray(calibration["extrinsic_cam2world"])
        cam = ext[:3, :3].T @ (geometry.surface + achieved_m * geometry.axis - ext[:3, 3])
        if cam[2] <= 0:
            return None
        proj = np.asarray(calibration["intrinsic_K"]) @ cam
        col, row = np.rint(proj[:2] / proj[2]).astype(int)
        if not (0 <= row < world.shape[0] and 0 <= col < world.shape[1]):
            return None
        delta = finite_points(world_patch(world, [row, col], 18)) - geometry.surface
        dist = delta @ geometry.axis
        lateral = delta - dist[:, None] * geometry.axis
        in_win = (np.linalg.norm(lateral, axis=1) < 0.030) & (abs(dist - achieved_m) < 0.012)
        if len(nearby := dist[in_win]) < 20:
            return None
        observed = float(np.median(nearby))
        support = lateral[in_win & (abs(dist - observed) < 0.007)]
        if len(support) < 12 or observed < 0.012 or (shifts and abs(observed - shifts[0]) > 0.008) or np.ptp(support @ np.cross(geometry.axis, [0, 0, 1])) < 0.012 or np.ptp(support[:, 2]) < 0.008:
            return None
        return observed

    @staticmethod
    def _inward_front_shift(world: np.ndarray, geometry: PullGeometry, front_bands: dict[float, float], expected_pos: float) -> float | None:
        shifts = [front_bands[lvl] - s for lvl, s in front_band_shifts(world, geometry, expected_pos).items() if lvl in front_bands and front_bands[lvl] - s >= 0.010]
        return float(np.mean(shifts)) if shifts else None

    @tool(name="close_panel")
    def close_panel(
        self,
        observation: RGBDFrameRef,
        panel: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")] | None = None,
        panel_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        face_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        travel_m: Annotated[float, Field(ge=0.04, le=0.35)] | None = None,
    ) -> ToolResult:
        """Close a visible sliding panel or drawer by pushing its front face inward.

        Args:
            observation: Current calibrated agentview RGB-D frame reference.
            panel: Describe the sliding front when using Molmo.
            panel_point: Confirmed [row, col] on the sliding front or handle.
            face_point: Optional [row, col] on the flat front face if ambiguous.
            travel_m: Optional inward push upper bound in metres (omit for closed-loop stop).
        """
        world = self._current_world(observation)
        if isinstance(world, ToolResult):
            return world
        resolved = resolve_pixel_or_ground(self._context, observation, world.shape[:2], query=panel, point=panel_point, role="panel")
        if isinstance(resolved, str):
            return error_result("localize", resolved)
        return self._close_from_pixels(world, resolved, face_point, travel_m, camera=observation.camera)

    def _close_from_pixels(
        self, world: np.ndarray, panel_point: list[int], face_point: list[int] | None, travel_m: float | None, *, camera: str = "agentview"
    ) -> ToolResult:
        prims, env = self._primitives, self._primitives.env
        eef_pos, _ = self._context.eef_pose()
        assert eef_pos is not None
        cam_pos = self._context.camera_pos(camera, fallback=eef_pos)
        geometry: PullGeometry | None = None
        try:
            geometry = measure_pull_geometry(world, panel_point, face_point, gripper=self._spec)
        except ValueError:
            if face_point is None and (nearby := nearby_handle_front(world, panel_point, gripper=self._spec)) is not None:
                geometry = nearby[1]
        if geometry is None:
            anchors = [panel_point] + ([face_point] if face_point is not None else [])
            ref_pts = finite_points(world_patch(world, panel_point, max(3, world.shape[0] // 80)))
            ref_xyz = np.median(ref_pts, axis=0) if len(ref_pts) else None
            fit = fit_vertical_plane(world, anchors, cam_pos, ref_xyz=ref_xyz, max_plane_dist=0.05)
            if fit is None and ref_xyz is not None:
                fit = fit_vertical_plane(world, anchors, cam_pos, ref_xyz=ref_xyz, max_xy_dist=0.35, max_plane_dist=0.05)
            if fit is not None:
                surf, ax = fit
                use_ref = ref_xyz is not None and float(ref_xyz[2]) >= float(surf[2]) - self._spec.pos_tol_coarse_m and abs(float((ref_xyz[:2] - surf[:2]) @ ax[:2])) <= 0.04
                geometry = PullGeometry(surf, ref_xyz if use_ref else surf, ax, 0.0)
        if geometry is None:
            return error_result("localize", "Could not fit vertical front plane at panel_point; select a pixel on a visible vertical panel face or protruding handle.")

        axis, cam_delta = geometry.axis.copy(), cam_pos[:2] - geometry.surface[:2]
        cos_cam = float(cam_delta @ axis[:2]) / max(float(np.linalg.norm(cam_delta)), 1e-6)
        if (geometry.protrusion <= 0.005 and cos_cam < 0.0) or cos_cam < -0.25:
            axis = -axis
        up, yaw = np.array([0.0, 0.0, 1.0]), float(np.arctan2(geometry.axis[1], geometry.axis[0]))
        yaw = float(np.arctan2(axis[1], axis[0]))
        anchor = geometry.surface.copy()
        anchor[2] = float(geometry.handle[2])
        z_low = float(anchor[2]) + self._spec.finger_length_m
        overhead_blocked = max(overhead_obstacle_cells(world, (anchor[:2] - d * axis[:2]).tolist(), z_low, z_low + self._spec.wrist_clearance_height_m, self._spec.palm_half_width_m) for d in (0.06, 0.12, 0.18)) >= 4

        tilt_quat = None
        if overhead_blocked:
            base_quat = top_down_quat(yaw, env.raw_obs()["robot0_eef_quat"])
            tilt_quat = (Rotation.from_rotvec(np.deg2rad(38.0) * np.cross(up, axis)) * Rotation.from_quat(base_quat)).as_quat().tolist()
        ready = anchor + (self._spec.palm_half_width_m + (0.03 if overhead_blocked else 0.02)) * axis + self._spec.carry_lift_m * up
        pre_contact, front_bands, moves = anchor + self._spec.finger_length_m * axis, front_band_shifts(world, geometry, 0.0), []

        prims.set_gripper(gripper=1.0, steps=8)
        if env.terminated or env.truncated:
            return ToolResult(data={"phase": "approach", "moves": moves, "terminated": env.terminated, "truncated": env.truncated})
        if carry_hops(prims, eef_pos, ready[:2], max(float(eef_pos[2]), float(ready[2])), 1.0, None):
            return ToolResult(data={"status": "succeeded" if env.terminated else "truncated", "phase": "approach", "moves": moves, "terminated": env.terminated, "truncated": env.truncated})

        attempted_ready = ready
        if tilt_quat is not None:
            move = prims.move_pose(xyz=ready.tolist(), target_quat=tilt_quat, gripper=1.0, tol=0.012, ori_tol=self._spec.ori_tol_rad, step_clip=self._spec.step_clip_fast_m, max_steps=100).data
            moves.append({"stage": "ready", **move})
            if not (env.terminated or env.truncated) and move["final_dist_m"] > 0.025:
                t18 = (Rotation.from_rotvec(np.deg2rad(18.0) * np.cross(up, axis)) * Rotation.from_quat(base_quat)).as_quat().tolist()
                move = prims.move_pose(xyz=ready.tolist(), target_quat=t18, gripper=1.0, tol=0.012, ori_tol=self._spec.ori_tol_rad, step_clip=self._spec.step_clip_fast_m, max_steps=100).data
                moves.append({"stage": "ready_fallback_18deg", **move})
            if not (env.terminated or env.truncated) and move["final_dist_m"] > 0.025:
                attempted_ready = anchor + (self._spec.palm_half_width_m + 0.04) * axis + self._spec.carry_lift_m * up
                move = move_pose_clear(prims, attempted_ready, yaw, gripper=1.0, tol=0.012, ori_tol=0.10, step_clip=0.025, max_steps=100)
                moves.append({"stage": "ready_fallback_upright", **move})
        else:
            move = move_pose_clear(prims, ready, yaw, gripper=1.0, tol=0.012, ori_tol=0.10, step_clip=0.025, max_steps=100)
            moves.append({"stage": "ready", **move})

        def _approach_fail(stage: str, msg: str, **extra: Any) -> ToolResult:
            return skill_result(
                env, "approach", error=None if (env.terminated or env.truncated) else msg, moves=moves,
                eef_pos=move.get("final_eef_pos") or self._context.eef_pose()[0], stage=stage,
                surface_normal=np.round(axis, 3).tolist(), handle_xyz=np.round(anchor, 4).tolist(),
                final_eef_pos=move.get("final_eef_pos"), final_dist_m=move.get("final_dist_m"), stalled=move.get("stalled"), **extra,
            )

        if env.terminated or env.truncated or move["final_dist_m"] > 0.025:
            return _approach_fail("ready", "Close approach did not converge", ready_xyz=np.round(attempted_ready, 4).tolist(), overhead_blocked=overhead_blocked)
        move = prims.move_to(xyz=pre_contact.tolist(), gripper=1.0, tol=0.010, step_clip=0.015, max_steps=80).data
        moves.append({"stage": "align", **move})
        if env.terminated or env.truncated or move["final_dist_m"] > 0.025:
            return _approach_fail("align", "Could not align in front of panel", target_xyz=np.round(pre_contact, 4).tolist())

        observed_inward = prev_inward = 0.0
        for step_idx, travel in enumerate(_linear_stops(0.06, 0.06, self._spec.max_linear_reach_m, travel_m)):
            move = prims.move_to(xyz=(anchor - travel * axis).tolist(), gripper=1.0, tol=self._spec.pos_tol_fine_m + 0.002, step_clip=self._spec.step_clip_fine_m, max_steps=90).data
            moves.append({"stage": "push", **move})
            if env.terminated or env.truncated:
                break
            expected_pos = float((np.asarray(move["final_eef_pos"]) - geometry.surface) @ axis)
            inward_now = -expected_pos
            world_now, _ = prims.camera_world_map(camera, world.shape[0])
            if (s := self._inward_front_shift(world_now, geometry, front_bands, expected_pos)) is not None:
                observed_inward = s
            step_progress, prev_inward = inward_now - prev_inward, max(prev_inward, inward_now)
            if (move.get("stalled") and inward_now >= 0.04) or (travel_m is None and step_idx > 0 and step_progress < 0.010):
                break

        if not (env.terminated or env.truncated):
            retreat = np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float) + self._spec.palm_half_width_m * axis + self._spec.palm_half_width_m * up
            prims.move_to(xyz=retreat.tolist(), gripper=1.0, tol=self._spec.pos_tol_coarse_m, step_clip=self._spec.step_clip_fast_m, max_steps=50)
            if tilt_quat is not None and not (env.terminated or env.truncated):
                move_pose_clear(prims, retreat, yaw, gripper=1.0, tol=self._spec.pos_tol_coarse_m, ori_tol=self._spec.ori_tol_rad, step_clip=self._spec.step_clip_fast_m, max_steps=60)
            world_done, _ = prims.camera_world_map(camera, world.shape[0])
            if (s := self._inward_front_shift(world_done, geometry, front_bands, -prev_inward)) is not None:
                observed_inward = max(observed_inward, s)
        return skill_result(env, "push", moves=moves, eef_pos=self._context.eef_pose()[0], stage="close", surface_normal=np.round(axis, 3).tolist(), handle_xyz=np.round(anchor, 4).tolist(), panel_point=panel_point, observed_inward_m=round(observed_inward, 4))


def _bind_linear_tool(context: SkillContext, method: str, tool_name: str) -> SkillBinding:
    skill = LinearPullSkill(context.state, context.primitives, grounder=context.grounder, robot_spec=context.spec, context=context)
    return bind_skill_tool(_SKILL_SPEC, getattr(skill, method), context, tool_name=tool_name)


def bind_pull(context: SkillContext) -> SkillBinding:
    """Bind the linear pull tool and describe its active localization inputs."""
    return _bind_linear_tool(context, "pull", "pull")


def bind_close_panel(context: SkillContext) -> SkillBinding:
    """Bind the close_panel skill to the current session's robot tools."""
    return _bind_linear_tool(context, "close_panel", "close_panel")
