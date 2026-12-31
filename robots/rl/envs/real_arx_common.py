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

"""ARX5 surface geometry, gripper constraints and motion previews."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.thresholds import BASELINE
from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.envs.real_franka_common import resolve_parallel_jaw_orientation
from robots.rl.envs.real_perception import TabletopPerception
from robots.rl.geometry import back_project_pixels, rpy_of, surface_geometry
from robots.rl.perception import CameraCapture
from rpent.tools import ToolResult
from rpent.utils.logging import get_logger

logger = get_logger("real_arx")


@dataclass(frozen=True)
class _Move:
    """Measured start and requested target shared by the candidates for one move."""

    side: str
    reading: dict
    current: np.ndarray
    current_rotation: np.ndarray
    requested: np.ndarray
    xyz: list[float] | None
    orientation_rpy: list[float] | None


@dataclass(frozen=True)
class _Hover:
    step: int
    token: str
    xyz: np.ndarray
    tool: np.ndarray
    arm: str | None

    def retry(self) -> str:
        """Return one executable hover in the policy's centimetre frame."""
        action = {
            "action": "move_to",
            "xyz": (self.xyz * 100).round(2).tolist(),
            "orientation_rpy": rpy_of(self.tool),
        }
        if self.arm is not None:
            action["arm"] = self.arm
        args = json.dumps({"actions": [action]}, separators=(",", ":"))
        return f" Check clearance. If clear, retry the hover first with execute_actions {args}"


@dataclass(frozen=True)
class _Transport:
    upright: np.ndarray
    tool: np.ndarray
    target: np.ndarray
    peak_z: float


def _motion_error(side: str, error: str, reason: str) -> ToolResult:
    return ToolResult(
        data={"arm": side, "status": "error", "error": error, "reason": reason}
    )


class ArxPlanning(TabletopPerception):
    """Compute single- and dual-arm candidates from measured state and recorded views."""

    # Rim fitting and hover clearance need the original mask and raised edge points.
    mask_erode_px = 0
    mad_sigma = None

    def _init_planning(self, env: ArxStation) -> None:
        self.cameras = tuple(env.views)
        self.coordinates = env.coordinates
        self.perception = env.perception
        self.center_min_height_m = env.perception.center_min_height_m
        self.motion = env.motion
        self._hover: dict[str, _Hover] = {}
        self._initial_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._grasp_z: dict[str, float] = {}
        self._scene_start = 0

    def _mask_metadata(self, cap: CameraCapture, mask: np.ndarray) -> dict:
        # Use the native mask, before any user-selected height band.
        edges = {
            "left": mask[:, 0],
            "right": mask[:, -1],
            "top": mask[0],
            "bottom": mask[-1],
        }
        touched = [name for name, edge in edges.items() if edge.any()]
        depths = cap.depth_m[mask.astype(bool, copy=False)]
        ratio = float(np.mean(np.isfinite(depths) & (depths > 0)))
        info = {"mask_edges": touched, "depth_valid_ratio": round(ratio, 4)}
        if touched or ratio < self.perception.min_mask_depth_ratio:
            info["geometry_warning"] = "Partial view or sparse depth."
        return info

    def _mask_surface_sample(
        self, samples: np.ndarray, metadata: dict, z_range_m: list[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        points, center = self._surface_sample(samples, z_range_m)
        table_z = self.coordinates.table_height_m
        if (
            z_range_m is not None
            or center is None
            or table_z is None
            or not self.perception.circular_rim
            or not 0 <= center[2] - table_z < self.center_min_height_m
            or len(points) < 100
        ):
            return points, center

        # A raised circular lip remains informative even when the camera crops
        # the far side. Keep the visible surface Z, not the lip height.
        top = np.percentile(points[:, 2], 95)
        if not 0.010 <= top - center[2] <= 0.040:
            return points, center
        rim = points[np.abs(points[:, 2] - top) <= 0.003]
        if len(rim) < 50:
            return points, center
        from components.tools.rgbd.geometry.geometry import FitOptions, fit_circle

        rim = rim[np.linspace(0, len(rim) - 1, min(len(rim), 900), dtype=int)]
        rim[:, 2] = top
        fit = fit_circle(
            rim,
            FitOptions(
                min_circle_coverage_deg=self.perception.rim_min_arc_deg,
                min_inlier_ratio=self.perception.rim_min_inlier_ratio,
                ransac_iterations=96,
            ),
        )
        if not fit.accepted:
            return points, center
        xy = np.array(fit.parameters["center"][:2])
        radius = fit.parameters["radius"]
        distance = np.linalg.norm(points[:, :2] - xy, axis=1)
        # Reject rings without a visible floor, disconnected objects and
        # circles inferred entirely outside the observed surface.
        bed = points[
            (distance <= min(0.020, radius / 3))
            & (np.abs(points[:, 2] - center[2]) < 0.005)
        ]
        if (
            radius < self.perception.rim_min_radius_m
            or len(bed) < 40
            or np.percentile(distance, 95) > radius + 0.006
        ):
            return points, center
        metadata["center_method"] = "circular_rim"
        return points, np.r_[xy, center[2]]

    def _matched_top(self, target: np.ndarray) -> float | None:
        # Only use masks from the current fixed view. A stale or clipped detection
        # may describe a different object at the requested XY.
        head = self.cameras[0]
        tops = []
        with self._perception_lock:
            for step, camera, mask in self._masks.values():
                if step != self.latest_step or camera != head:
                    continue
                cap = self.latest_snapshot.cameras[head]
                if "geometry_warning" in self._mask_metadata(cap, mask):
                    continue
                points, center = self._surface_sample(cap.sample_mask(mask))
                surface = surface_geometry(points, center=center)
                if surface is None:
                    continue
                if np.linalg.norm(target[:2] - surface["world_xyz"][:2]) <= 0.01:
                    tops.append(surface["top_z_m"])
        # Repeated segment calls can describe the same object.
        if not tops or max(tops) - min(tops) > 0.005:
            return None
        return max(tops)

    def _target_top(
        self, target: np.ndarray, tool: np.ndarray, wrist: str | None
    ) -> float | None:
        """Use only stable head pixels in the closing corridor after hovering."""
        head = self.cameras[0]
        cap = self.latest_snapshot.cameras[head]
        match = self.motion.hover_match_m
        fingers = self.motion.open_fingers
        stride = max(1, min(cap.depth_shape) // 180)
        with self._perception_lock:
            masks = [
                (self._steps[step].cameras, camera, mask)
                for step, camera, mask in reversed(self._masks.values())
                if camera in (head, wrist) and step >= self._scene_start
            ]
        # Prefer a direct head mask. Wrist detections are a fallback only.
        for source, camera, mask in sorted(masks, key=lambda item: item[1] != head):
            if mask[[0, -1], :].any() or mask[:, [0, -1]].any():
                continue
            if camera == head:
                rows, cols = np.nonzero(mask[::stride, ::stride])
                rows, cols = rows * stride, cols * stride
            else:
                # A moving wrist mask is valid only in its own recorded frame.
                points = source[camera].sample_mask(mask)
                near = np.linalg.norm(points[:, :2] - target[:2], axis=1) <= match
                if np.count_nonzero(near) < 20:
                    continue
                masked_z = np.median(points[near, 2])
                rows, cols = np.mgrid[
                    : cap.depth_shape[0] : stride, : cap.depth_shape[1] : stride
                ]
            stable = (
                np.abs(source[head].depth_m[rows, cols] - cap.depth_m[rows, cols])
                <= match
            )
            points = back_project_pixels(
                cap.depth_m, rows[stable], cols[stable], cap.calibration
            )
            x, y = ((points[:, :2] - target[:2]) @ tool[:2, :2]).T
            center = points[(np.abs(x) <= match) & (np.abs(y) <= match), 2]
            if len(center) < 5:
                continue
            if camera != head:
                top = float(np.median(center))
                if abs(masked_z - top) <= 2 * match:
                    return top
                continue
            inside = (np.abs(x) <= fingers.half_width_m) & (
                np.abs(y) <= fingers.half_depth_m
            )
            if np.count_nonzero(inside) >= 20:
                return float(np.percentile(points[inside, 2], 95))
        return None

    def _support_height(
        self,
        wrist: str,
        target: np.ndarray,
        tool: np.ndarray,
        top: float,
        *,
        preclose: bool,
    ) -> float | None:
        """Measure a common support relative to the target in the existing wrist frame."""
        cap = self.latest_snapshot.cameras[wrist]
        fingers = self.motion.open_fingers
        match = self.motion.hover_match_m
        margin = fingers.table_clearance_m
        stride = max(1, min(cap.depth_shape) // 180)
        rows, cols = np.mgrid[
            : cap.depth_shape[0] : stride, : cap.depth_shape[1] : stride
        ]
        points = back_project_pixels(cap.depth_m, rows, cols, cap.calibration)
        x, y = ((points[:, :2] - target[:2]) @ tool[:2, :2]).T
        inside = (np.abs(x) <= fingers.half_width_m) & (
            np.abs(y) <= fingers.half_depth_m
        )
        x, y, z = x[inside], y[inside], points[inside, 2]
        center = z[(np.abs(x) <= match) & (np.abs(y) <= match)]
        if len(center) < 20:
            return None
        reference = float(np.median(center))
        if abs(reference - top) > 2 * match:
            return None

        # A common wrist height bias cancels in the difference.
        drop = reference - z
        surface = x[np.abs(drop) <= match]
        if len(surface) < 20:
            return None
        left, right = np.percentile(surface, [5, 95])
        if not left < 0 < right:
            return None

        def surface_drop(region: np.ndarray) -> float | None:
            if np.count_nonzero(region) < 20:
                return None
            level = float(np.median(drop[region]))
            # A narrow line of edge pixels is not a support surface.
            band = region & (np.abs(drop - level) <= match / 2)
            if np.count_nonzero(band) < 20 or np.ptp(y[band]) < match:
                return None
            return level

        flanks = (x < left, x > right)
        raised = (drop > match) & (top - drop > margin)
        # A narrow raised support can be surrounded by much more visible table.
        levels = [surface_drop(flank & raised) for flank in flanks]
        if None not in levels:
            if abs(levels[0] - levels[1]) > match or min(levels) < 2 * margin:
                return None
            return top - min(levels)

        if not preclose:
            return None
        # A one-sided patch must not obstruct the intended tip height. Require
        # independent table evidence on both sides before deepening a grasp.
        table = (drop > match) & (np.abs(top - drop) <= margin)
        table_levels = []
        for flank, level in zip(flanks, levels, strict=True):
            if level is not None and level < margin + fingers.min_overlap_m:
                return None
            region = flank & table
            if np.count_nonzero(region) <= np.count_nonzero(flank & raised):
                return None
            table_drop = surface_drop(region)
            if table_drop is None:
                return None
            table_levels.append(table_drop)
        return 0.0 if abs(table_levels[0] - table_levels[1]) <= match else None

    def _grasp_surfaces(
        self,
        move: _Move,
        rotation: np.ndarray,
        *,
        open_jaws: bool,
        preclose: bool,
    ) -> tuple[float | None, float | None]:
        """Share support and pre-close target heights across jaw-equivalent branches."""
        current, target = move.current, move.requested
        fingers = self.motion.open_fingers
        support = top = None
        if (
            open_jaws
            and fingers is not None
            and target[2] < current[2]
            and np.linalg.norm(target[:2] - current[:2]) <= self.motion.hover_match_m
            and rotation[2, 2] <= -np.cos(np.deg2rad(5))
        ):
            # Both parallel-jaw branches sweep the same region.
            preclose = preclose and fingers.min_overlap_m > 0
            wrist = f"{move.side}_wrist" if len(self.env.active) > 1 else "wrist"
            top = self._target_top(target, rotation, wrist if preclose else None)
            if top is not None:
                support = self._support_height(
                    wrist, target, rotation, top, preclose=preclose
                )
        return support, top if preclose else None

    def _fingertip_target(
        self,
        move: _Move,
        tool: np.ndarray,
        opening: float,
        support: float | None,
        top: float | None,
    ) -> tuple[np.ndarray, str] | ToolResult:
        """Apply clearance and overlap in the TCP frame of this candidate."""
        requested, xyz = move.requested, move.xyz
        fingers = self.motion.open_fingers
        target = requested
        limit_note = ""
        table_floor = self.env.fingertip_floor(tool, opening=opening)
        floor = table_floor + (support or 0.0)
        limit = ""
        if target[2] < floor - 1e-9:
            limit = "fingertip_support_limit" if support else "fingertip_table_limit"
            if xyz is None or move.current[2] - floor < BASELINE.min_step_m:
                reason = (
                    "No motion sent. Open fingers at the support clearance limit. Do not descend further."
                    if support
                    else "No motion sent. Lift before changing orientation or translating at the open-finger table limit. Do not descend further."
                )
                return _motion_error(move.side, limit, reason)
            # Only shorten a requested descent. Never silently lift
            # the TCP in response to a turn or horizontal move.
            target = np.array([*requested[:2], floor])
        elif top is not None:
            # Work in TCP coordinates. Bound extra travel by the measured
            # TCP-to-tip reach, even when the requested tips miss the target.
            reach = table_floor - fingers.table_clearance_m
            ceiling = top + reach - fingers.min_overlap_m
            extra = requested[2] - ceiling
            if extra > 0:
                if support is not None and ceiling >= floor and extra <= reach:
                    limit = "fingertip_grasp_overlap"
                    target = np.array([*requested[:2], ceiling])
                elif requested[2] - reach >= top > fingers.table_clearance_m:
                    limit_note = "Fingertips may miss the target. Requested Z unchanged. Verify grasp."
        if limit:
            applied_z = self.coordinates.points(target)[2]
            limit_note = (
                f"{limit} requested_z={xyz[2] * 100:.2f} cm, "
                f"target_z={applied_z * 100:.2f} cm. Do not descend further."
            )
        return target, limit_note

    def _orientation_options(
        self,
        move: _Move,
        requested: np.ndarray,
        *,
        translating: bool,
        open_jaws: bool,
    ) -> tuple[tuple[np.ndarray, str], ...]:
        """Rank jaw-equivalent targets in the same frame for every explicit move."""
        literal = ((requested, "requested"),)
        if not self.env.parallel_jaw_symmetry:
            return literal
        # Pure in-hand rotation is an intentional change of object orientation.
        # A partially closed gripper alone does not establish a grasp.
        if not open_jaws and not (
            translating and self.env.has_contact(move.side, move.reading)
        ):
            return literal
        preferred = resolve_parallel_jaw_orientation(move.current_rotation, requested)
        flipped = not np.allclose(preferred, requested)
        options = ((preferred, "flipped" if flipped else "requested"),)
        if open_jaws:
            alternative = preferred @ np.diag([-1.0, -1.0, 1.0])
            options += ((alternative, "requested" if flipped else "flipped"),)
        return options

    def _return_orientation(self, move: _Move) -> tuple[np.ndarray, bool] | None:
        """Use the measured start orientation on a high approach back to this arm's start."""
        current, target = move.current, move.requested
        initial = self._initial_poses.get(move.side)
        if initial is None or min(current[2], target[2], initial[0][2]) < 0.10:
            return None
        origin, tool = initial
        distance = np.linalg.norm(target - origin)
        # Only use the outer neighborhood as an alternative for an unreachable
        # translation. Do not rotate on small adjustments or while leaving home.
        if (
            distance > self.motion.return_retry_radius_m
            or np.linalg.norm(current - origin)
            < distance + self.motion.return_min_progress_m
        ):
            return None
        return tool, distance <= self.motion.return_radius_m

    def _preview_pose(
        self,
        move: _Move,
        target: np.ndarray,
        tool: np.ndarray,
        opening: float,
        *,
        open_jaws: bool = False,
    ) -> tuple[dict, dict]:
        """Keep the J6 command paired with its preview for the same motion token."""
        params = self.env.wrist_pose(
            move.side, target, tool, opening=opening, open_jaws=open_jaws
        )
        return params, self.env.preview_pose(move.side, move.reading, **params)

    def _preview_lower_hover(
        self,
        move: _Move,
        target: np.ndarray,
        tools: tuple[tuple[np.ndarray, str], ...],
    ) -> str:
        side, reading = move.side, move.reading
        xyz = self.coordinates.points(target)
        top = self._matched_top(xyz)
        if top is None or top <= self.coordinates.table_height_m:
            return ""
        opening = self.env.opening(reading, reading["state"])
        for clearance in self.motion.hover_clearances_m:
            z = round(top + clearance, 4)
            if z >= xyz[2]:
                continue
            candidate = self.coordinates.world_position(np.array([*xyz[:2], z]))
            if candidate[2] <= 0:
                continue
            for tool, branch in tools:
                flipped = branch == "flipped"
                self._check_cancelled()
                _, plan = self._preview_pose(
                    move, candidate, tool, opening=opening, open_jaws=True
                )
                status = plan["status"]
                logger.info(
                    "ARX5 %s IK preview only, requested_m=%s candidate_z_m=%.4f "
                    "top_z_m=%.4f flipped=%s status=%s",
                    side,
                    xyz.tolist(),
                    z,
                    top,
                    flipped,
                    status,
                )
                if status in ("prepared", "completed"):
                    hover = _Hover(
                        self.latest_step,
                        reading["control"]["token"],
                        np.array([*xyz[:2], z]),
                        tool,
                        side if len(self.env.active) > 1 else None,
                    )
                    self._hover[side] = hover
                    return " IK preview passed at a lower Z." + hover.retry()
                if status != "ik_rejected":
                    return ""
        return ""

    def _preview_transport(
        self,
        move: _Move,
        target: np.ndarray,
        upright: np.ndarray,
    ) -> _Transport | None:
        """Try the smallest outward tilt that leaves room at the joint limits."""
        side, reading, current = move.side, move.reading, move.current
        if (
            not self.motion.transport_tilts_deg
            or not self.env.parallel_jaw_symmetry
            or side not in self._grasp_z
            or not self.env.has_contact(side, reading)
            or upright[2, 2] > -np.cos(np.deg2rad(self.motion.placement_tilt_deg))
            or current[2] - target[2] >= BASELINE.min_step_m
            or np.linalg.norm(target - current) <= 0.005
        ):
            return None
        # Near the pickup surface only an upward lift can change pitch.
        transit_z = self._grasp_z[side] + 0.040
        if target[2] <= transit_z or (
            current[2] <= transit_z
            and np.linalg.norm(target[:2] - current[:2])
            > self.motion.placement_xy_tolerance_m
        ):
            return None
        radial = target[:2] - self.env.bases[side][:2, 3]
        radius = np.linalg.norm(radial)
        if radius < 1e-6:
            return None
        opening = self.env.opening(reading, reading["state"])
        for degrees in self.motion.transport_tilts_deg:
            angle = np.deg2rad(degrees)
            direction = np.r_[radial / radius * np.sin(angle), -np.cos(angle)]
            # Shortest swing of the approach axis without added jaw twist.
            axis = np.cross(upright[:, 2], direction)
            sine = np.linalg.norm(axis)
            if sine < 1e-6:
                continue
            tool = (
                Rotation.from_rotvec(axis * (np.arcsin(sine) / sine)).as_matrix()
                @ upright
            )
            self._check_cancelled()
            _, plan = self._preview_pose(move, target, tool, opening=opening)
            margin = plan.get("goal_joint_margin_deg")
            logger.info(
                "ARX5 %s transport preview tilt_deg=%g goal_joint_margin_deg=%s status=%s",
                side,
                degrees,
                margin,
                plan["status"],
            )
            if plan["status"] == "prepared":
                if (
                    margin is not None
                    and margin >= self.motion.transport_joint_margin_deg
                ):
                    return _Transport(upright, tool, target, float(current[2]))
            elif plan["status"] != "ik_rejected":
                break
        return None

    def _preview_shorter_lift(
        self,
        move: _Move,
        target: np.ndarray,
        opening: float,
    ) -> str:
        # A long vertical retreat can run out of joint travel. Only
        # suggest a checked waypoint, never execute a shorter lift here.
        for fraction in (0.5, 0.25):
            self._check_cancelled()
            point = self.coordinates.points(
                move.current + fraction * (target - move.current)
            ).round(4)
            waypoint = self.coordinates.world_position(point)
            _, preview = self._preview_pose(
                move,
                waypoint,
                move.current_rotation,
                opening=opening,
                open_jaws=True,
            )
            if preview["status"] == "prepared":
                return (
                    f" Shorter lift IK preview passed at xyz={(point * 100).round(2).tolist()} cm"
                    " with unchanged orientation. Clearance unverified."
                )
            if preview["status"] != "ik_rejected":
                break
        return ""

    def _preview_restored_hover(
        self,
        move: _Move,
        hover: _Hover,
        opening: float,
        status: str,
    ) -> str:
        suggestion = " Restored approach failed the new preview."
        if (
            status == "ik_rejected"
            and move.xyz[2] > hover.xyz[2] + self.motion.hover_match_m
        ):
            # A candidate from before a waypoint must pass IK again before
            # it can be suggested. Never substitute a different height.
            candidate = self.coordinates.world_position(hover.xyz)
            _, preview = self._preview_pose(
                move, candidate, hover.tool, opening=opening, open_jaws=True
            )
            if preview["status"] in ("prepared", "completed"):
                suggestion += " IK preview passed at a lower Z." + hover.retry()
        return suggestion
