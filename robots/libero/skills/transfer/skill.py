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

"""Composed tabletop transfer skill over recorded LIBERO observations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.tools.rgbd.geometry.clearance import find_accessible_entry, query_vertical_access
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.skills.base import (
    PANDA_SPEC,
    SkillBinding,
    SkillContext,
    bind_skill_tool,
    error_result,
    is_top_down,
    move_pose_clear,
    parse_skill_markdown,
    resolve_pixel_or_ground,
    top_down_quat,
    validate_active_frame,
)
from robots.libero.tools import LiberoPrimitives
from rpent.tools import ToolResult, tool

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from rpent.session import EnvState

_SKILL_SPEC = parse_skill_markdown(Path(__file__).with_name("SKILL.md"))


def _prefer_text_over_occluded_point(target_point: list[int], point_res: ToolResult, text_res: ToolResult) -> bool:
    """Return True when text segmentation finds the clicked target behind an occluder."""
    text_measure = text_res.data.get("measurement") or {}
    if text_res.is_error or "xyz" not in text_measure or float(text_res.data.get("score") or 0.0) < 0.20:
        return False
    box = text_res.data.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    x1, y1, x2, y2 = (float(v) for v in box)
    margin = max(12.0, 0.15 * max(x2 - x1, y2 - y1))
    if not (x1 - margin <= float(target_point[1]) <= x2 + margin and y1 - margin <= float(target_point[0]) <= y2 + margin):
        return False
    point_measure = point_res.data.get("measurement") or {}
    if point_res.is_error or "xyz" not in point_measure:
        return True
    if text_measure.get("roofed_cavity") and not point_measure.get("roofed_cavity"):
        return True
    if abs(float(point_measure["xyz"][2]) - float(text_measure["xyz"][2])) > 0.04:
        return True
    point_xyz, text_xyz = point_res.data.get("world_xyz"), text_res.data.get("world_xyz")
    if point_xyz is None or text_xyz is None:
        return False
    if float(np.linalg.norm(np.subtract(point_xyz, text_xyz))) > 0.08:
        return True
    p_span, t_span = point_measure.get("span_xy_m"), text_measure.get("span_xy_m")
    if (
        float(text_res.data.get("score") or 0.0) >= 0.50
        and isinstance(p_span, (list, tuple)) and len(p_span) == 2
        and isinstance(t_span, (list, tuple)) and len(t_span) == 2
    ):
        return max(float(p_span[0]), float(p_span[1])) < 0.035 and max(float(t_span[0]), float(t_span[1])) >= 0.05
    return False


class TransferSkill:
    """Measure source grasp and target receptacle geometry and execute bounded transfer."""

    def __init__(
        self,
        *,
        state: EnvState,
        primitives: LiberoPrimitives,
        sam3_client: Sam3Client,
        grounder: VisualGrounder | None,
        check_cancelled: Callable[[], None],
        robot_spec: Any = None,
    ) -> None:
        self.state = state
        self._primitives = primitives
        self._sam3_client = sam3_client
        self._grounder = grounder
        self._check_cancelled = check_cancelled
        self._spec = robot_spec or PANDA_SPEC
        self._context = SkillContext(
            state=state, primitives=primitives, sam3_client=sam3_client,
            grounder=grounder, check_cancelled=check_cancelled, robot_spec=self._spec,
        )

    def _load_valid_world_map(self, observation: RGBDFrameRef) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        suffix = "_high" if observation.resolution == "high" else ""
        try:
            world_map = self.state.load(f"{observation.camera}_world{suffix}.npz", step=observation.step)
        except (FileNotFoundError, KeyError):
            return None, {"error": "World map not available"}
        if world_map.ndim != 3 or world_map.shape[2] < 3:
            return None, {"error": "World map has invalid shape"}
        return world_map, None

    @staticmethod
    def _valid_patch(world_map: np.ndarray, row: int, col: int, r: int) -> np.ndarray:
        patch = world_map[max(0, row - r) : row + r + 1, max(0, col - r) : col + r + 1, :3].reshape(-1, 3)
        return patch[np.isfinite(patch).all(axis=1) & (np.abs(patch).sum(axis=1) > 0)].astype(np.float64)

    def _measure_local_flat_support(self, observation: RGBDFrameRef, point: list[int]) -> dict[str, Any]:
        """Measure a small local horizontal support patch directly around ``point``."""
        world_map, load_err = self._load_valid_world_map(observation)
        if load_err is not None or world_map is None:
            return load_err or {"error": "World map not available"}
        height, width = world_map.shape[:2]
        row, col = int(point[0]), int(point[1])
        if not (0 <= row < height and 0 <= col < width):
            return {"error": "Destination pixel is outside the observation"}
        inner = self._valid_patch(world_map, row, col, 4)
        if len(inner) < 9:
            return {"error": "Too few valid depth pixels near destination_point"}
        xy = np.median(inner[:, :2], axis=0)
        z_center = float(np.median(inner[:, 2]))
        outer = self._valid_patch(world_map, row, col, max(8, min(height, width) // 24))
        near = outer[(np.hypot(outer[:, 0] - xy[0], outer[:, 1] - xy[1]) <= 0.045) & (np.abs(outer[:, 2] - z_center) <= 0.03)]
        if len(near) < 20:
            return {"error": "Local destination support patch is too sparse"}
        if float(np.ptp(np.percentile(near[:, 2], [20, 80]))) > 0.015 or float(np.percentile(near[:, 2], 95)) - z_center > 0.025:
            return {"error": "Local destination patch is not a clear flat support"}
        spans = np.percentile(near[:, :2], 95, axis=0) - np.percentile(near[:, :2], 5, axis=0)
        if np.any(spans < 0.015):
            return {"error": "Local destination support patch is too narrow"}
        return {
            "xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(z_center, 4)],
            "span_xy_m": [round(float(v), 4) for v in spans],
            "local_surface_fallback": True,
        }

    def _measure_local_cavity(self, observation: RGBDFrameRef, point: list[int]) -> dict[str, Any]:
        """Measure a recessed cavity or roofed overhang opening directly around ``point``."""
        world_map, load_err = self._load_valid_world_map(observation)
        if load_err is not None or world_map is None:
            return load_err or {"error": "World map not available"}
        height, width = world_map.shape[:2]
        row, col = int(point[0]), int(point[1])
        if not (0 <= row < height and 0 <= col < width):
            return {"error": "Destination pixel is outside the observation"}
        if len(inner := self._valid_patch(world_map, row, col, 5)) < 10:
            return {"error": "Too few valid depth pixels near destination_point"}
        click_xyz = np.median(inner, axis=0)
        stride = max(1, min(height, width) // 256)
        all_pts = world_map[::stride, ::stride, :3].reshape(-1, 3)
        all_valid = all_pts[np.isfinite(all_pts).all(axis=1) & (np.abs(all_pts).sum(axis=1) > 0)].astype(np.float64)
        near = all_valid[np.hypot(all_valid[:, 0] - click_xyz[0], all_valid[:, 1] - click_xyz[1]) <= 0.10]
        floor_pts = near[(np.hypot(near[:, 0] - click_xyz[0], near[:, 1] - click_xyz[1]) <= 0.06) & (np.abs(near[:, 2] - click_xyz[2]) <= 0.030)]
        if len(floor_pts) < 15:
            return {"error": "Local destination cavity patch is too sparse"}
        has_roof, ceiling_z = query_vertical_access(near, click_xyz[:2], float(click_xyz[2]), gripper=self._spec)
        if not has_roof:
            wall_pts = near[near[:, 2] >= click_xyz[2] + 0.030]
            if len(wall_pts) < 12 or len({int(((a + np.pi) / (0.5 * np.pi)) % 4) for a in np.arctan2(wall_pts[:, 1] - click_xyz[1], wall_pts[:, 0] - click_xyz[0])}) < 2:
                return {"error": "Local destination patch is not a bounded cavity"}
        xy = np.median(floor_pts[:, :2], axis=0)
        spans = np.percentile(floor_pts[:, :2], 95, axis=0) - np.percentile(floor_pts[:, :2], 5, axis=0)
        floor_z = float(np.percentile(floor_pts[:, 2], 30))
        extra: dict[str, Any] = {"ceiling_z": round(ceiling_z, 4)} if (has_roof and ceiling_z is not None) else {}
        z = max(floor_z + 0.015, min(floor_z + 0.035, ceiling_z - 0.030)) if (has_roof and ceiling_z is not None) else floor_z + 0.035
        return {
            "xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z), 4)],
            "span_xy_m": [round(max(0.03, float(v)), 4) for v in spans],
            "local_cavity_fallback": True,
            "roofed_cavity": has_roof,
            **extra,
        }

    def _apply_destination_fallbacks(
        self, observation: RGBDFrameRef, role: str, destination_point: list[int] | None, measure: dict[str, Any]
    ) -> tuple[dict[str, Any], str | None]:
        if destination_point is None:
            return measure, None
        if role == "support_surface" and "xyz" not in measure:
            local = self._measure_local_flat_support(observation, destination_point)
            if "xyz" in local:
                return local, "local_surface"
        elif role == "container_opening":
            if "xyz" not in measure or not measure.get("roofed_cavity"):
                local_cav = self._measure_local_cavity(observation, destination_point)
                if "xyz" in local_cav and ("xyz" not in measure or (local_cav.get("roofed_cavity") and float(measure["xyz"][2]) - float(local_cav["xyz"][2]) > 0.05)):
                    return local_cav, "local_cavity"
        return measure, None

    def _transfer_from_pixels(
        self,
        observation: RGBDFrameRef,
        target_point: list[int],
        destination: str,
        clearance_z: float | None,
        relation: Literal["in", "on"],
        destination_point: list[int] | None,
        *,
        target: str | None = None,
    ) -> ToolResult:
        step = observation.step
        source_role = "adaptive_grasp"
        destination_role = "support_surface" if relation == "on" else "container_opening"

        def _seg(**kw: Any) -> ToolResult:
            return self._primitives.segment(state=self.state, step=step, camera=observation.camera, resolution=observation.resolution, **kw)

        measurements: dict[str, dict[str, Any]] = {}
        evidence: dict[str, Any] = {}
        for role, options in (
            (source_role, {"point": target_point}),
            (destination_role, {"point": destination_point} if destination_point is not None else {"prompt": destination}),
        ):
            self._check_cancelled()
            result = _seg(measure=role, **options)
            cur_measure = result.data.get("measurement") or {}
            source_tag = "pixel" if options.get("point") is not None else "sam3_text"
            if options.get("point") is not None and (result.is_error or "xyz" not in cur_measure):
                retry = _seg(measure=role, min_score=0.05, **options)
                if not retry.is_error and "xyz" in (retry.data.get("measurement") or {}):
                    result = retry
            elif role == destination_role and destination_point is None and (result.is_error or "xyz" not in cur_measure) and self._grounder is not None:
                wm, _ = self._load_valid_world_map(observation)
                shape = wm.shape[:2] if wm is not None else (0, 0)
                grounded = resolve_pixel_or_ground(self._context, observation, shape, query=destination, point=None, role="destination")
                if isinstance(grounded, list):
                    pt_res = _seg(measure=role, point=grounded)
                    if not pt_res.is_error and "xyz" in (pt_res.data.get("measurement") or {}):
                        result, source_tag = pt_res, "molmo_point"
            if role == source_role and target:
                text_result = _seg(measure=source_role, prompt=target)
                if _prefer_text_over_occluded_point(target_point, result, text_result):
                    result, source_tag = text_result, "sam3_text"
            elif role == destination_role and destination_point is not None and destination:
                dest_m = result.data.get("measurement") or {}
                if result.is_error or "xyz" not in dest_m or (destination_role == "container_opening" and not dest_m.get("roofed_cavity")):
                    text_result = _seg(measure=destination_role, prompt=destination)
                    if _prefer_text_over_occluded_point(destination_point, result, text_result):
                        result, source_tag = text_result, "sam3_text"
            raw_measure = result.data.get("measurement") or {}
            measure = raw_measure
            if role == destination_role:
                measure, fallback_tag = self._apply_destination_fallbacks(observation, role, destination_point, {} if result.is_error else raw_measure)
                if fallback_tag is not None:
                    measurements[role] = measure
                    evidence["destination"] = {"source": fallback_tag}
                    continue
            if result.is_error or "xyz" not in measure:
                detail = measure.get("error") or result.data.get("world_error") or result.data.get("error")
                return ToolResult(
                    data={"error": f"{role} measurement unavailable: {detail}" if detail else f"{role} measurement unavailable", "phase": "localize", "measurement": measure, "segment": result.data},
                    capture_observation=False,
                )
            measurements[role] = measure
            evidence["target" if role == source_role else "destination"] = {"source": source_tag}
        return self._execute_measurements(step, measurements, clearance_z, observation=observation, evidence=evidence)

    def _execute_measurements(
        self,
        step: int,
        measurements: dict[str, dict[str, Any]],
        clearance_z: float | None,
        *,
        observation: RGBDFrameRef | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> ToolResult:
        grasp = measurements["adaptive_grasp"]
        pick = np.asarray(grasp["xyz"])
        dest_role = "support_surface" if "support_surface" in measurements else "container_opening"
        place = np.asarray(measurements[dest_role]["xyz"], dtype=float)
        offset_xy = np.asarray(pick[:2], dtype=float) - np.asarray(grasp.get("center_xy", pick[:2]), dtype=float)
        if isinstance(src_span := grasp.get("span_xy_m"), (list, tuple)) and len(src_span) == 2:
            half_extent = 0.5 * np.maximum(np.asarray(src_span, dtype=float), 0.0)
            offset_xy = np.clip(offset_xy, -half_extent, half_extent)
        place[:2] += offset_xy
        if dest_role == "support_surface":
            source_height = grasp.get("support_z")
            if source_height is None and observation is not None:
                world_map, _ = self._load_valid_world_map(observation)
                if world_map is not None:
                    finite = np.isfinite(world_map).all(axis=2) & (np.abs(world_map).sum(axis=2) > 0)
                    near = finite & (np.hypot(world_map[..., 0] - pick[0], world_map[..., 1] - pick[1]) <= 0.22) & (world_map[..., 2] <= pick[2] - 0.010)
                    if near.any():
                        source_height = float(np.percentile(world_map[near, 2], 15))
            lift = max(float(pick[2]) - float(source_height) + 0.015, 0.015) if source_height is not None and float(pick[2]) >= float(source_height) else 0.015
            place[2] += lift
        span = measurements[dest_role].get("span_xy_m", [0.0, 0.0])
        opening_radius = 0.5 * float(min(span)) if isinstance(span, (list, tuple)) and len(span) == 2 else 0.0
        narrow_source = isinstance(src_span, (list, tuple)) and len(src_span) == 2 and min(float(src_span[0]), float(src_span[1])) < 0.025
        out = self._execute_transfer(
            step,
            {"top_grasp": pick.round(4).tolist(), dest_role: place.round(4).tolist()},
            clearance_z,
            target_yaw=grasp.get("yaw"),
            tilt_away_xy=grasp.get("tilt_away_xy"),
            observation=observation,
            opening_radius_m=opening_radius,
            narrow_source=narrow_source,
        )
        if evidence:
            out.data["evidence"] = evidence
        return out

    def _transfer_frame_error(self, observation: RGBDFrameRef) -> ToolResult | None:
        checked = validate_active_frame(self.state, self._primitives.env, observation)
        if isinstance(checked, str):
            return error_result("localize", "Episode ended before transfer") if "Episode ended" in checked else ToolResult(data={"error": checked}, capture_observation=False)
        return None

    def _overhead_ceiling(self, observation: RGBDFrameRef, place: list[float], opening_radius_m: float = 0.0) -> tuple[np.ndarray, float] | None:
        world, load_err = self._load_valid_world_map(observation)
        if load_err is not None or world is None:
            return None
        cam_xy = self._context.camera_pos(observation.camera, step=observation.step)[:2]
        eef, _ = self._context.eef_pose()
        z_low = float(place[2]) + self._spec.finger_length_m
        eef_xy = eef[:2] if (eef is not None and eef.size >= 3 and float(eef[2]) > z_low - 0.05) else None
        return find_accessible_entry(world, place, gripper=self._spec, cam_xy=cam_xy, opening_radius_m=opening_radius_m, exclude_xy=eef_xy)

    def _execute_transfer(
        self,
        step: int,
        poses: dict[str, list[float]],
        clearance_z: float | None,
        *,
        target_yaw: float | None = None,
        tilt_away_xy: list[float] | None = None,
        observation: RGBDFrameRef | None = None,
        opening_radius_m: float = 0.0,
        narrow_source: bool = False,
    ) -> ToolResult:
        pick = poses["top_grasp"]
        place = poses["support_surface"] if "support_surface" in poses else poses["container_opening"]
        if np.linalg.norm(np.subtract(place[:2], pick[:2])) < 0.03:
            return error_result("localize", "Source and destination overlap")
        if clearance_z is None:
            clearance_z = round(max(pick[2], place[2]) + 0.14, 4)
            home_eef, _ = self._context.home_eef_pose()
            if home_eef is not None and len(home_eef) >= 3:
                clearance_z = round(min(max(round(max(pick[2], place[2]) + 0.04, 4), clearance_z), round(float(home_eef[2]) + 0.18, 4)), 4)
        horizontal_entry, standoff_m = None, 0.14
        if observation is not None and "container_opening" in poses:
            if (ceiling := self._overhead_ceiling(observation, place, opening_radius_m)) is not None:
                horizontal_entry, standoff_m = ceiling[0].tolist(), ceiling[1]
        min_ap = 0.0022 if (target_yaw is not None or narrow_source) else 0.006
        result = self._execute_pick_place(
            step=step, pick_xyz=pick, place_xyz=place, clearance_z=clearance_z, target_yaw=target_yaw,
            min_aperture_m=min_ap, tilt_away_xy=tilt_away_xy, horizontal_entry=horizontal_entry, entry_standoff_m=standoff_m,
        )
        if not result.is_error or "poses" not in result.data:
            result.data["poses"] = poses
        return result

    def _execute_pick_place(
        self,
        *,
        step: int,
        pick_xyz: list[float],
        place_xyz: list[float],
        clearance_z: float,
        target_yaw: float | None = None,
        min_aperture_m: float = 0.006,
        tilt_away_xy: list[float] | None = None,
        horizontal_entry: list[float] | None = None,
        entry_standoff_m: float = 0.14,
    ) -> ToolResult:
        prims, spec = self._primitives, self._spec
        env = prims.env
        pick, place = np.asarray(pick_xyz, dtype=float), np.asarray(place_xyz, dtype=float)
        if not np.isfinite([*pick, *place, clearance_z]).all():
            return ToolResult(data={"error": "Pick, place and clearance must be finite"}, capture_observation=False)
        if horizontal_entry is None and clearance_z < max(pick[2], place[2]) + 0.04:
            return ToolResult(data={"error": "Clearance must be at least 4 cm above pick and release"}, capture_observation=False)
        entry_dir = None
        if horizontal_entry is not None:
            raw_e = np.asarray(horizontal_entry, dtype=float)
            if not np.isfinite(raw_e).all() or (en := float(np.linalg.norm(raw_e))) <= 1e-4:
                return ToolResult(data={"error": "horizontal_entry must be a non-zero 2D vector"}, capture_observation=False)
            entry_dir = raw_e / en

        phase, moves, descend_contact_stall = "approach", [], False
        def cur_eef() -> np.ndarray:
            eef, _ = self._context.eef_pose()
            return eef if eef is not None else np.asarray(env.raw_obs()["robot0_eef_pos"], dtype=float)
        def cur_grip() -> float:
            ap = self._context.gripper_aperture()
            return ap if ap is not None else float(np.abs(env.raw_obs()["robot0_gripper_qpos"]).sum())

        def outcome(error: str | None = None) -> ToolResult:
            res: dict[str, Any] = {
                "source_step": step, "phase": phase, "moves": moves,
                "aperture_m": round(cur_grip(), 4), "terminated": env.terminated, "truncated": env.truncated,
            }
            if entry_dir is not None:
                res["horizontal_entry"] = True
            if error is not None:
                res["error"] = error
            if error is not None or not (res["terminated"] or res["truncated"]):
                res["eef_xyz"] = [round(float(x), 4) for x in cur_eef()]
                if moves:
                    res["last_move"] = {k: moves[-1].get(k) for k in ("phase", "target_xyz", "final_eef_pos", "final_dist_m", "stalled") if k in moves[-1]}
            if res["terminated"]:
                res["status"] = "succeeded"
            elif error is not None:
                res["status"] = "failed"
            elif res["truncated"]:
                res["status"] = "truncated"
            else:
                rec = {"pick_xyz": pick.tolist(), "place_xyz": place.tolist(), "clearance_z": float(clearance_z), "target_yaw": target_yaw}
                if entry_dir is not None:
                    rec.update({"horizontal_entry": entry_dir.tolist(), "entry_standoff_m": float(entry_standoff_m)})
                res["status"], res["recovery"] = "needs_continuation", rec
            return ToolResult(data=res)

        def move(xyz: np.ndarray, grip: float, clip: float, tol_ov: float | None = None) -> ToolResult | None:
            tol = tol_ov if tol_ov is not None else (0.005 if phase == "descend" and target_yaw is not None else 0.009)
            r = prims.move_to(xyz=xyz.tolist(), gripper=grip, step_clip=clip, tol=tol, max_steps=180, target_yaw=target_yaw if phase == "approach" else None)
            moves.append({"phase": phase, **r.data})
            if env.terminated or env.truncated:
                return outcome()
            if not r.is_error and "final_eef_pos" in r.data:
                act = np.asarray(r.data["final_eef_pos"])
                dxy, dz, st = float(np.linalg.norm(act[:2] - xyz[:2])), float(act[2] - xyz[2]), bool(r.data.get("stalled"))
                if (
                    (phase == "descend" and target_yaw is not None and dxy <= 0.008 and 0 <= dz <= 0.012)
                    or (phase == "lower" and entry_dir is None and dxy <= 0.020 and 0.0 <= dz <= 0.050 and (st or dz <= 0.020))
                    or (phase == "descend" and dxy <= 0.010 and 0.0 <= dz <= 0.015 and st)
                    or (phase == "lift" and dxy <= 0.015 and 0.0 <= -dz <= 0.025 and st)
                ):
                    return None
                if phase == "descend" and st and dxy <= 0.012 and dz > 0.0 and float(act[2]) < high - 0.02 and float(np.linalg.norm(xyz[:2] - pick[:2])) < 1e-4:
                    nonlocal descend_contact_stall
                    descend_contact_stall = True
                    return None
            max_err = max(tol, 0.015) if entry_dir is not None else tol
            if r.is_error or r.data["final_dist_m"] > max_err or abs(r.data.get("final_yaw_error_rad", 0)) > 0.02:
                return outcome(f"Motion did not converge during {phase}")
            return None

        high = max(clearance_z, float(cur_eef()[2]))
        above_pick = np.array([pick[0], pick[1], high])
        if entry_dir is not None:
            exy, insert_z = place[:2] + float(entry_standoff_m) * entry_dir, float(place[2]) + spec.palm_clearance_z_m
            above_place, entry_pose, insert_pose = np.array([exy[0], exy[1], high]), np.array([exy[0], exy[1], insert_z]), np.array([place[0], place[1], insert_z])
        else:
            above_place = np.array([place[0], place[1], high])
        cur_quat = self._context.eef_pose()[1]
        tilted_approach, away_3d = False, np.zeros(3)
        if entry_dir is None and tilt_away_xy is not None and target_yaw is not None:
            away_xy = np.asarray(tilt_away_xy, dtype=float)
            if (an := float(np.linalg.norm(away_xy))) > 1e-4:
                away_3d = np.array([away_xy[0] / an, away_xy[1] / an, 0.0])
                base_q = top_down_quat(float(target_yaw), cur_quat)
                tilt_q = (Rotation.from_rotvec(np.deg2rad(spec.rim_obstacle_tilt_deg) * np.cross([0.0, 0.0, 1.0], away_3d)) * Rotation.from_quat(base_q)).as_quat().tolist()
                pres = prims.move_pose(xyz=above_pick.tolist(), target_quat=tilt_q, gripper=-1.0, tol=0.012, ori_tol=spec.ori_tol_rad, step_clip=spec.step_clip_fast_m, max_steps=100).data
                moves.append({"phase": phase, **pres})
                if env.terminated or env.truncated:
                    return outcome()
                if pres.get("final_dist_m", 1.0) > 0.025:
                    return outcome("Motion did not converge during approach")
                tilted_approach = True
        if not tilted_approach and not is_top_down(cur_quat):
            if entry_dir is None and np.linalg.norm((above_pick - cur_eef())[:2]) > 0.05 and (stop := move(above_pick, -1.0, 0.025)):
                return stop
            moves.append({"phase": phase, **move_pose_clear(prims, above_pick.tolist(), float(target_yaw or 0.0), gripper=-1.0, tol=0.012, ori_tol=spec.ori_tol_rad, step_clip=spec.step_clip_fast_m)})
            if env.terminated or env.truncated:
                return outcome()

        mid_pick = np.array([pick[0], pick[1], min(high, float(pick[2]) + spec.carry_lift_m)])
        desc_clip = 0.015 if entry_dir is not None else None
        desc_segs = (("descend", above_pick, mid_pick, -1.0, spec.step_clip_fast_m, desc_clip), ("descend", mid_pick, pick, -1.0, 0.012, None)) if abs(high - float(pick[2])) > spec.carry_hop_m else (("descend", above_pick, pick, -1.0, 0.012, None),)
        lift_clip = spec.step_clip_fine_m if target_yaw is not None else spec.step_clip_fast_m
        if tilted_approach:
            s_start = np.array([pick[0], pick[1], min(high, float(pick[2]) + spec.palm_half_width_m)])
            s_end = s_start + spec.palm_half_y_m * away_3d
            transfer_start = np.array([s_end[0], s_end[1], high])
            lift_segs = (("lift", pick, s_start, 1.0, spec.step_clip_fine_m, None), ("lift", s_start, s_end, 1.0, spec.step_clip_fine_m, None), ("lift", s_end, transfer_start, 1.0, spec.step_clip_fine_m, None))
        elif entry_dir is not None:
            lift_segs, transfer_start = (("lift", pick, above_pick, 1.0, 0.012, 0.009),), above_pick
        else:
            lift_segs = (("lift", pick, mid_pick, 1.0, 0.012, None), ("lift", mid_pick, above_pick, 1.0, lift_clip, None)) if abs(high - float(pick[2])) > spec.carry_hop_m else (("lift", pick, above_pick, 1.0, 0.012, None),)
            transfer_start = above_pick
        appr_segs = () if (tilted_approach or (entry_dir is not None and not is_top_down(cur_quat))) else (("approach", cur_eef().copy(), above_pick, -1.0, 0.025, None),)
        place_segs = (("transfer", transfer_start, above_place, 1.0, 0.018, 0.012), ("lower", above_place, entry_pose, 1.0, 0.012, 0.010), ("insert", entry_pose, insert_pose, 1.0, 0.012, 0.015)) if entry_dir is not None else (("transfer", transfer_start, above_place, 1.0, 0.018, None), ("lower", above_place, place, 1.0, 0.012, None))

        lifted = False
        for phase, start, end, grip, clip, tol_ov in (*appr_segs, *desc_segs, *lift_segs, *place_segs):
            if phase == "descend" and descend_contact_stall:
                continue
            if phase == "lift" and not lifted:
                lifted, open_ap = True, cur_grip()
                prims.set_gripper(gripper=1.0, steps=16 if (target_yaw is not None or descend_contact_stall) else 10)
                if env.terminated or env.truncated:
                    return outcome()
                if not min_aperture_m <= cur_grip() <= open_ap - 0.004:
                    if descend_contact_stall:
                        prims.set_gripper(gripper=-1.0, steps=6)
                    return outcome("Grasp aperture does not show a held object")
                if descend_contact_stall or (target_yaw is not None and entry_dir is None):
                    probe = cur_eef().copy()
                    probe[2] += 0.03
                    if stop := move(probe, 1.0, 0.008):
                        return stop
                    if cur_grip() < min_aperture_m:
                        if descend_contact_stall:
                            prims.set_gripper(gripper=-1.0, steps=6)
                        return outcome("Grasp aperture indicates a lost object during the lift check")
            if (n := max(1, int(np.ceil(np.linalg.norm((end - start)[:2]) / spec.carry_hop_m)))) > 8:
                return outcome(f"Waypoint distance is out of range during {phase}")
            for portion in np.linspace(1 / n, 1, n):
                wp = start + portion * (end - start)
                if phase == "lift" and descend_contact_stall and wp[2] < (cz := float(cur_eef()[2])) - 0.002:
                    wp = np.array([wp[0], wp[1], cz])
                if stop := move(wp, grip, clip, tol_ov):
                    return stop
                if grip > 0 and cur_grip() < min_aperture_m:
                    return outcome("Grasp aperture indicates a lost object")
        phase = "release"
        prims.release(max_steps=15 if entry_dir is not None else 25)
        if entry_dir is not None and not (env.terminated or env.truncated):
            prims.move_to(xyz=entry_pose.tolist(), gripper=-1.0, step_clip=0.020, tol=0.015, max_steps=60)
        return outcome()

    @tool(name="transfer")
    def transfer(
        self,
        observation: RGBDFrameRef,
        destination: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")],
        target: Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")] | None = None,
        target_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        destination_point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        clearance_z: float | None = None,
        relation: Literal["in", "on"] = "in",
    ) -> ToolResult:
        """Move a visible object into a receptacle or onto a support in one call.

        Args:
            observation: Current calibrated RGB-D frame reference.
            destination: Describe the intended receiving object in the scene.
            target: Describe the object, including identifying appearance or context.
                Requires Molmo when target_point is omitted.
            target_point: Confirmed [row, col] on the visible top of the target in
                this frame. Required without Molmo and takes precedence over target.
            destination_point: Confirmed [row, col] on the receiving object or flat tabletop spot.
            clearance_z: Optional travel height in metres for the route.
            relation: Use "in" for containment in an open receptacle and "on"
                for resting on a support such as a plate, shelf, or clear tabletop spot. Pass it explicitly.
        """
        if error := self._transfer_frame_error(observation):
            return error
        if target_point is None:
            wm, _ = self._load_valid_world_map(observation)
            shape = wm.shape[:2] if wm is not None else (0, 0)
            resolved = resolve_pixel_or_ground(self._context, observation, shape, query=target, point=None, role="target")
            if isinstance(resolved, str):
                return error_result("localize", resolved)
            target_point = resolved
        return self._transfer_from_pixels(
            observation, target_point, destination, clearance_z, relation, destination_point, target=target,
        )


def bind_transfer(context: SkillContext) -> SkillBinding | None:
    """Bind the transfer tool to the session's active perception services."""
    if context.sam3_client is None:
        return None
    skill = TransferSkill(
        state=context.state, primitives=context.primitives, sam3_client=context.sam3_client,
        grounder=context.grounder, check_cancelled=context.check_cancelled, robot_spec=context.spec,
    )
    return bind_skill_tool(_SKILL_SPEC, skill.transfer, context)
