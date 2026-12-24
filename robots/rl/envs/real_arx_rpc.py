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

"""ARX5 station v1 RPC client. The operator owns both local CAN services."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.observation import ArxConfig, PoseError, SnapshotClient, pose_matrix
from robots.arx5.thresholds import BASELINE
from robots.rl.envs.real_arx_config import ArxEvaluation
from robots.rl.envs.real_franka_common import normalize_realsense_depth_m
from robots.rl.geometry import Coordinates, grasp_axes
from rpent.utils.logging import get_logger

logger = get_logger("real_arx")

# Motor settling between contact and transport is larger than sample-to-sample jitter.
CONTACT_DRIFT_RAD = 0.20
PATH_ROTATION_RAD = 0.15
TRANSPORT_END_J6_M = 0.015


def _same_wrist(first: dict, current: dict) -> bool:
    """Compare measured wrist poses independently of gripper travel."""
    a, b = pose_matrix(first), pose_matrix(current)
    return (
        np.linalg.norm(a[:3, 3] - b[:3, 3]) <= BASELINE.model_feedback_m
        and Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
        <= BASELINE.rotation_rad
    )


def _same_hold(first: dict, current: dict) -> bool:
    return (
        _same_wrist(first, current)
        and abs(first["gripper_position_rad"] - current["gripper_position_rad"])
        <= BASELINE.gripper_endpoint_rad
    )


def _depth_ranges(ranges: dict, cfg: ArxConfig) -> dict[str, tuple[float, float]]:
    if not isinstance(ranges, dict) or ranges.keys() - cfg.cameras.keys():
        raise ValueError(f"Expected camera names in depth_range_m, got {ranges!r}")
    result = {}
    for name in cfg.cameras:
        bounds = ranges.get(name, [0.05, 5.0])
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(v) not in (int, float) for v in bounds)
            or not 0 < bounds[0] < bounds[1] <= 5.0
        ):
            raise ValueError(
                f"Expected 0 < min < max <= 5 m for {name}, got {bounds!r}"
            )
        result[name] = tuple(bounds)
    return result


@dataclass(frozen=True)
class _Contact:
    token: str
    opening: float
    close_target_rad: float

    def stable(self, opening: float, open_rad: float) -> bool:
        """Reaching the commanded stop no longer indicates contact."""
        margin = BASELINE.gripper_endpoint_rad
        return (
            self.close_target_rad + margin < opening < open_rad - margin
            and abs(opening - self.opening) <= CONTACT_DRIFT_RAD
        )


class ArxStation:
    """Translate a calibrated dual X5 station into one or two active arms."""

    def __init__(
        self,
        config: Path | ArxEvaluation,
        arm: str | None = None,
        task: str | None = None,
        *,
        allow_motion: bool = False,
    ):
        settings = (
            config if isinstance(config, ArxEvaluation) else ArxEvaluation.load(config)
        )
        cfg = ArxConfig.load(Path(settings.station))
        self.station_sha256 = hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()
        arm = settings.arm if arm is None else arm
        self.task = settings.task if task is None else task
        self.perception = settings.perception
        self.motion = settings.motion
        self.close_targets = {
            "left": settings.left_close_rad or settings.close_target_rad,
            "right": settings.right_close_rad or settings.close_target_rad,
        }
        self.depth_ranges = _depth_ranges(settings.depth_range_m, cfg)
        self._warmed_up = False
        self._contacts: dict[str, _Contact] = {}
        self.active = ("left", "right") if arm == "dual" else (arm,)
        self.bases = {
            side: np.asarray(cfg.arms[side].table_from_base)
            for side in ("left", "right")
        }
        origin = np.mean([self.bases[s][:3, 3] for s in self.active], axis=0)
        self.coordinates = Coordinates(
            origin, np.eye(3), table_height_m=-float(origin[2])
        )
        self.offset = np.asarray(cfg.j6_to_tcp_m, float)
        if self.offset.shape != (3,) or self.offset[0] <= 0:
            raise ValueError(
                "Expected J6 to grasp TCP offset in metres along positive X"
            )
        self.axes = grasp_axes(np.asarray(settings.jaw_axis_j6), self.offset)
        # Keep the physical tip envelope anchored to the station reference.
        self.fingertip_paths = {}
        fingers = self.motion.open_fingers
        if fingers is not None:
            w, d = fingers.half_width_m, fingers.half_depth_m
            self.tips_tcp = np.array(
                [[x, y, fingers.extension_m] for x in (-w, w) for y in (-d, d)]
            )
            tips = (self.offset + self.tips_tcp @ self.axes.T).tolist()
            for side, base in self.bases.items():
                self.fingertip_paths[side] = {
                    "tips_j6": tips,
                    "table_normal": base[2, :3].tolist(),
                    "base_height_m": float(base[2, 3]),
                    "clearance_m": fingers.table_clearance_m,
                }
        self.parallel_jaw_symmetry = settings.parallel_jaw_symmetry
        self.can_ports = settings.can_ports
        if (
            set(self.can_ports) != set(self.bases)
            or len(set(self.can_ports.values())) != 2
            or not all(
                isinstance(p, str) and p.strip() for p in self.can_ports.values()
            )
        ):
            raise ValueError("Expected distinct left and right CAN ports")
        self.views = (
            {
                "overview": "head",
                "left_wrist": "left_wrist",
                "right_wrist": "right_wrist",
            }
            if arm == "dual"
            else {"third_person": "head", "wrist": f"{arm}_wrist"}
        )
        endpoints = [urlsplit(cfg.arms[side].endpoint) for side in self.bases]
        if len({endpoint.port for endpoint in endpoints}) != 2 or any(
            endpoint.scheme != "http"
            or endpoint.hostname != "127.0.0.1"
            or not endpoint.port
            for endpoint in endpoints
        ):
            raise ValueError("Expected distinct loopback HTTP ports on the ARX5 host")
        self.calibration = self._check_calibration()
        self.clients = {s: Arx5EnvClient(s, cfg.arms[s]) for s in self.bases}
        self.snapshots = SnapshotClient(cfg, tuple(self.views.values()))
        self.allow_motion = allow_motion
        self.after_s: float | None = None

    @staticmethod
    def opening(reading: dict, state: dict) -> float:
        """Normalize a measured motor position using this arm's endpoints."""
        closed = reading["gripper_closed_rad"]
        width = (state["gripper_position_rad"] - closed) / (
            reading["gripper_open_rad"] - closed
        )
        return float(np.clip(width, 0, 1))

    def _pad_shift(self, opening: float) -> float:
        opened = self.motion.pad_shift_open_m
        closed = self.motion.pad_shift_closed_m
        if closed is None:
            return opened
        return closed + float(np.clip(opening, 0, 1)) * (opened - closed)

    def pad_offset(self, opening: float) -> np.ndarray:
        """Return the J6-to-contact-centre vector at the measured jaw opening."""
        return self.offset + self.axes[:, 2] * self._pad_shift(opening)

    def tcp_pose(
        self, side: str, j6: np.ndarray, *, opening: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map a measured base-relative J6 transform to the table-frame grasp pose."""
        wrist = self.bases[side] @ j6
        return (wrist @ [*self.pad_offset(opening), 1])[:3], wrist[:3, :3] @ self.axes

    def fingertip_floor(self, tool: np.ndarray, *, opening: float = 1.0) -> float:
        """Minimum TCP height in table coordinates for the open gripper."""
        return float(
            self.motion.open_fingers.table_clearance_m
            - (self.tips_tcp @ tool[2]).min()
            + self._pad_shift(opening) * tool[2, 2]
        )

    def wrist_pose(
        self,
        side: str,
        target: np.ndarray,
        tool: np.ndarray,
        *,
        opening: float = 1.0,
        open_jaws: bool = False,
    ) -> dict:
        """Map the table-frame grasp pose to a base-relative SDK command."""
        base = self.bases[side]
        center = base[:3, :3].T @ (target - base[:3, 3])
        wrist = base[:3, :3].T @ tool @ self.axes.T
        params = {
            "xyz": (center - wrist @ self.pad_offset(opening)).tolist(),
            "quaternion_xyzw": Rotation.from_matrix(wrist).as_quat().tolist(),
        }
        if open_jaws and self.fingertip_paths:
            params["fingertip_path"] = self.fingertip_paths[side]
        return params

    def _check_calibration(self) -> dict:
        mounts = {
            side: self.coordinates.points(base[:3, 3])
            for side, base in self.bases.items()
        }
        delta = mounts["left"] - mounts["right"]
        spacing = float(np.linalg.norm(delta))
        if spacing <= 0.1 or delta[1] <= 0:
            raise ValueError(
                f"Expected separated mounts with left at higher Y, got L-R {delta} m"
            )
        if not np.allclose(np.mean([mounts[s] for s in self.active], axis=0), 0):
            raise ValueError(
                f"Expected active mounts centered at the origin, got {mounts}"
            )

        # Exercise the same conversions as feedback and command preparation, without RPC.
        errors = {}
        for side in self.bases:
            j6 = np.eye(4)
            j6[:3, 3] = [0.22, -0.03, 0.11]
            residuals = []
            for opening, angles in (
                (1.0, [0, 0, 0]),
                (0.5, [0.3, -0.6, 1.2]),
                (0.0, [-0.7, 0.1, -1.5]),
            ):
                j6[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
                xyz, tool = self.tcp_pose(side, j6, opening=opening)
                target = self.coordinates.world_position(self.coordinates.points(xyz))
                cmd = self.wrist_pose(side, target, tool, opening=opening)
                residuals.append(float(np.linalg.norm(cmd["xyz"] - j6[:3, 3])))
                restored = Rotation.from_quat(cmd["quaternion_xyzw"]).as_matrix()
                if residuals[-1] > 1e-5 or not np.allclose(
                    restored, j6[:3, :3], atol=1e-5
                ):
                    raise ValueError(f"{side} J6/TCP round trip failed at {angles} rad")
            errors[side] = max(residuals)
        return {
            "origin_m": self.coordinates.origin.tolist(),
            "table_height_m": self.coordinates.table_height_m,
            "mounts_general_m": {s: v.tolist() for s, v in mounts.items()},
            "spacing_m": spacing,
            "j6_to_tcp_m": self.offset.tolist(),
            "j6_to_pad_open_m": self.pad_offset(1.0).tolist(),
            "j6_to_pad_closed_m": self.pad_offset(0.0).tolist(),
            "max_roundtrip_error_m": errors,
            "depth_range_m": self.depth_ranges,
            "views": self.views,
        }

    def get_task_language(self) -> str:
        """Return the unmodified task given to the evaluator."""
        return self.task

    def close(self) -> None:
        """Release client resources without stopping station services."""
        self.snapshots.close()
        for client in self.clients.values():
            client.close()

    def _validate(self, side: str, reading: dict) -> None:
        if (
            reading["schema"] != "rpent.arx5.status.v1"
            or reading["arm"] != side
            or reading["tcp_frame"] != f"{side}_sdk_zero"
            or reading["arm_type"] != 0
            or reading["can_port"] != self.can_ports[side]
        ):
            raise ValueError(f"Unexpected X5-2023 controller for {side}")
        if self.allow_motion and side in self.active:
            limits = reading.get("motion_limits", {})
            if (
                limits.get("record_pose_only", False)
                or limits.get("threshold_multiplier", 1) != 1
            ):
                self.allow_motion = False
                raise RuntimeError(
                    f"{side} requires endpoint verification and baseline thresholds for RL motion, got {limits}"
                )

    def observe(self, side: str) -> dict:
        """Read fresh state and the one-use token belonging to this arm."""
        if side not in self.active:
            raise ValueError(f"Inactive arm: {side}")
        reading = self.clients[side].observe()
        self._validate(side, reading)
        return reading

    def capture(self) -> dict:
        """Read the selected RGB-D views."""
        return self.capture_with_poses()[0]

    def capture_with_poses(self) -> tuple[dict, dict]:
        """Pair images with the same validated poses used for wrist calibration."""
        # Check the arm services before requesting the first RGB-D snapshot.
        if self.allow_motion and not self._warmed_up:
            for side in self.active:
                self._motion_token(side, self.observe(side))
        after_s = self.after_s
        policy = self.perception
        for attempt in range(1, policy.warmup_attempts + 1):
            sample = self.snapshots.capture(after_s=after_s)
            for side in self.bases:
                self._validate(side, sample.poses[side])
            frames = {}
            ratios = {}
            for name, source in self.views.items():
                view = sample.frames[source]
                low, high = self.depth_ranges[source]
                depth = normalize_realsense_depth_m(
                    view.depth_m, depth_unit="m", min_valid_m=low, max_valid_m=high
                )
                valid = np.isfinite(depth)
                ratios[source] = float(valid.mean())
                fx, fy, cx, cy = (view.intrinsics[k] for k in ("fx", "fy", "cx", "cy"))
                frames[name] = (
                    view.rgb,
                    np.where(valid, depth, 0),
                    {
                        "intrinsic_K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                        "extrinsic_cam2world": view.table_from_camera.tolist(),
                        "depth_valid_ratio": ratios[source],
                        "depth_range_m": list(self.depth_ranges[source]),
                        "capture_attempts": attempt,
                    },
                )
            if self._warmed_up:
                return frames, sample.poses
            logger.info(
                "ARX5 initial depth valid ratios (attempt %s) %s", attempt, ratios
            )
            if (
                min(ratios.values()) >= policy.warmup_target_ratio
                or attempt == policy.warmup_attempts
            ):
                if min(ratios.values()) < policy.warmup_min_ratio:
                    raise RuntimeError(
                        f"Expected at least {policy.warmup_min_ratio:g} fraction of valid initial depth per camera, got {ratios}"
                    )
                self._warmed_up = True
                return frames, sample.poses
            after_s = time.monotonic()
            time.sleep(policy.warmup_delay_s)

    def _motion_token(self, side: str, reading: dict) -> str:
        if not self.allow_motion or side not in self.active:
            raise PermissionError("ARX5 motion disabled for this arm")
        control = reading.get("control")
        if not control or not control["ready"] or not control["token"]:
            raise RuntimeError(f"{side} motion service not ready")
        self._validate(side, reading)
        target = self.close_targets[side]
        if target is not None:
            self._check_close_target(reading, target)
        return control["token"]

    @staticmethod
    def _check_close_target(reading: dict, target: float) -> None:
        if not reading.get("motion_limits", {}).get("close_target_rad"):
            raise RuntimeError("Arm service does not support partial closing")
        closed, opened = reading["gripper_closed_rad"], reading["gripper_open_rad"]
        if not closed < target < opened:
            raise ValueError(
                f"Expected close target between {closed} and {opened} rad, got {target}"
            )

    def preview_pose(self, side: str, reading: dict, **params: Any) -> dict:
        """Check the entire interpolated path against the current command token."""
        token = self._motion_token(side, reading)
        if "fingertip_path" in params and not reading.get("motion_limits", {}).get(
            "fingertip_path"
        ):
            return {"status": "fingertip_path_unsupported"}
        return self.clients[side].call(
            "preview_interpolated_pose", token=token, **params
        )

    def has_contact(self, side: str, reading: dict) -> bool:
        """Check that this arm still holds the last verified gripper contact."""
        contact = self._contacts.get(side)
        opening = reading["state"]["gripper_position_rad"]
        return (
            contact is not None
            and contact.token == reading["control"]["token"]
            and contact.stable(opening, reading["gripper_open_rad"])
        )

    def _repeat_close(self, side: str, reading: dict) -> dict:
        """Reobserve a verified contact instead of closing against it again."""
        fresh = self.observe(side)
        before, state = reading["state"], fresh["state"]
        stable = (
            fresh["control"] == reading["control"]
            and self.has_contact(side, reading)
            and self.has_contact(side, fresh)
            and state["observed_at_s"] > before["observed_at_s"]
            and all(
                np.max(np.abs(s["joint_velocities_rad_s"])) <= BASELINE.stationary_rad_s
                for s in (before, state)
            )
            and _same_hold(before, state)
        )
        if not stable:
            self._contacts.pop(side, None)
        logger.info(
            "ARX5 %s repeated close: contact_verified=%s command_sent=False",
            side,
            stable,
        )
        return {
            "status": "stationary_contact" if stable else "contact_changed",
            "ok": stable,
            "command_sent": False,
            "control": fresh["control"],
            "feedback": state,
        }

    def pose_error(
        self,
        reading: dict,
        state: dict,
        params: dict,
    ) -> PoseError:
        """Compare the requested pad pose with feedback at its own jaw opening."""
        wrist = Rotation.from_quat(params["quaternion_xyzw"])
        offset = self.pad_offset(self.opening(reading, reading["state"]))
        center = np.asarray(params["xyz"]) + wrist.apply(offset)
        return PoseError.measure(
            state,
            center,
            wrist,
            offset,
            measured_offset=self.pad_offset(self.opening(reading, state)),
        )

    def _grip_check(
        self, reading: dict, contact: _Contact | None
    ) -> Callable[[dict], bool] | None:
        """Require the same verified contact or calibrated jaw endpoint throughout."""
        before = reading["state"]["gripper_position_rad"]
        open_rad = reading["gripper_open_rad"]
        closed_rad = reading["gripper_closed_rad"]
        margin = BASELINE.gripper_endpoint_rad
        # Without verified contact the jaws must stay at the same endpoint.
        target = self.close_targets[reading["arm"]] or closed_rad
        endpoint = min(
            (open_rad, closed_rad, target), key=lambda value: abs(before - value)
        )
        if contact is None and abs(before - endpoint) > margin:
            return None

        def grip_stable(state: dict) -> bool:
            opening = state["gripper_position_rad"]
            if contact is None:
                return abs(opening - endpoint) <= margin
            return contact.stable(opening, open_rad) and abs(opening - before) <= 0.15

        return grip_stable

    def _on_path(
        self, reading: dict, state: dict, params: dict, *, hold_sent: bool
    ) -> bool:
        """Check a stopped wrist against the controller's finite line and rotation arc."""
        before = reading["state"]
        if _same_wrist(before, state):
            return hold_sent
        start = np.asarray(before["tcp_xyz_m"])
        actual = np.asarray(state["tcp_xyz_m"])
        goal = np.asarray(params["xyz"])
        displacement = goal - start
        rotations = Rotation.from_quat(
            [before["tcp_quaternion_xyzw"], params["quaternion_xyzw"]]
        )
        turning_in_place = displacement @ displacement <= 1e-12
        if turning_in_place:
            # A turn in place has no translational progress to project.
            travel = (rotations[1] * rotations[0].inv()).as_rotvec()
            delta = (
                Rotation.from_quat(state["tcp_quaternion_xyzw"]) * rotations[0].inv()
            ).as_rotvec()
        else:
            travel, delta = displacement, actual - start
        progress = delta @ travel
        if progress <= 0:
            return False
        fraction = min(1.0, progress / (travel @ travel))
        waypoint = {
            "xyz": start + fraction * displacement,
            "quaternion_xyzw": Slerp([0, 1], rotations)(fraction).as_quat(),
        }
        error = self.pose_error(reading, state, waypoint)
        corridor = BASELINE.replan_position_m
        # Allow extra wrist deflection under load only at a held translation endpoint.
        end_limit = corridor
        if (
            not turning_in_place
            and hold_sent
            and self.has_contact(reading["arm"], reading)
        ):
            end_limit = TRANSPORT_END_J6_M
        # Near the end of the wrist path, rotation can magnify TCP error.
        # Keep checking both points at intermediate stops, including pure turns.
        at_end = (
            fraction == 1.0
            if turning_in_place
            else np.linalg.norm(actual - goal) <= end_limit
        )
        return (
            error.j6_m <= (end_limit if at_end else corridor)
            and np.deg2rad(error.angle_deg) <= PATH_ROTATION_RAD
            and (at_end or error.tcp_m <= corridor)
        )

    def command(self, side: str, reading: dict, method: str, **params: Any) -> dict:
        """Send once. Cancel and disable further motion on uncertain delivery."""
        self._motion_token(side, reading)
        contact_valid = side not in self._contacts or self.has_contact(side, reading)
        client = self.clients[side]
        gripper = method == "set_gripper"
        closing = gripper and params["mode"] == "close"
        if closing and self.close_targets[side] is not None:
            params.setdefault("close_target_rad", self.close_targets[side])
        target = params.get("close_target_rad")
        position = reading["state"]["gripper_position_rad"]
        if target is not None:
            if target != self.close_targets[side]:
                self._check_close_target(reading, target)
            if not closing or target - position > BASELINE.gripper_endpoint_rad:
                raise ValueError("Expected a close target in the closing direction")
        closed_rad = target if target is not None else reading["gripper_closed_rad"]
        try:
            if closing and side in self._contacts:
                return self._repeat_close(side, reading)
            if target is not None and target >= position:
                # A settled jaw can be slightly past its target. Never reopen on close.
                return {
                    "status": "closed_grasp_unconfirmed",
                    "ok": True,
                    "command_sent": False,
                    "control": reading["control"],
                    "feedback": reading["state"],
                }
            contact = self._contacts.get(side)
            grip_stable = None
            if method == "move_interpolated_pose" and contact_valid:
                grip_stable = self._grip_check(reading, contact)

            def pose_reached(state: dict) -> bool:
                return (
                    grip_stable is not None
                    and grip_stable(state)
                    and self.pose_error(reading, state, params).within_limits(
                        tcp_m=self.motion.tcp_recheck_m
                    )
                )

            limits = reading.get("motion_limits", {})
            if limits.get("per_command_recheck"):
                if method == "move_interpolated_pose":
                    if grip_stable is not None and limits.get("hold_on_stall"):
                        params["early_recheck"] = "hold"
                    elif grip_stable is not None and limits.get("partial_recheck"):
                        params["early_recheck"] = "partial"
                    else:
                        params["early_recheck"] = grip_stable is not None
                elif closing or (gripper and limits.get("partial_recheck")):
                    params["early_recheck"] = True
            result = client.command(method, reading, **params)
            received = time.monotonic()
            initial_status = result["status"]
            samples = {}
            if (
                method == "move_interpolated_pose"
                and initial_status == "not_reached"
                and result.get("feedback")
            ):
                samples["initial"] = result["feedback"]
            if (
                initial_status == "not_reached"
                and result["command_sent"] is True
                and result.get("feedback")
                and not result["control"]["ready"]
                and not result.get("error")
                and (gripper or grip_stable is not None)
            ):
                initial = result["feedback"]

                def can_pause(state: dict) -> bool:
                    if not _same_hold(initial, state):
                        return False
                    if gripper:
                        # A jam or unconfirmed contact must stop the batch before a lift.
                        opening = state["gripper_position_rad"]
                        return reading["gripper_closed_rad"] <= opening <= reading[
                            "gripper_open_rad"
                        ] and _same_wrist(reading["state"], state)
                    return (
                        grip_stable is not None
                        and grip_stable(state)
                        and self._on_path(
                            reading,
                            state,
                            params,
                            hold_sent=result.get("hold_sent") is True,
                        )
                    )

                result = client.recheck(
                    result,
                    pose_reached=None if gripper else pose_reached,
                    stationary_partial=can_pause,
                    samples=samples if not gripper else None,
                    gripper_mode=params["mode"] if gripper else None,
                    opening_before=position,
                    gripper_limits=(reading["gripper_open_rad"], closed_rad),
                )
            if samples:
                for stage, state in samples.items():
                    residual = self.pose_error(reading, state, params)
                    logger.info(
                        "ARX5 %s recheck motion_id=%s stage=%s tcp_mm=%.3f j6_mm=%.3f "
                        "angle_deg=%.3f max_speed_rad_s=%.4f opening_rad=%.4f "
                        "pose_and_grip_ok=%s status=%s",
                        side,
                        result.get("motion_id"),
                        stage,
                        residual.tcp_m * 1000,
                        residual.j6_m * 1000,
                        residual.angle_deg,
                        np.max(np.abs(state["joint_velocities_rad_s"])),
                        state["gripper_position_rad"],
                        pose_reached(state),
                        result["status"],
                    )
            if result.get("motion_id"):
                logger.info(
                    "ARX5 %s %s motion_id=%s controller=%s status=%s plateau=%s hold_sent=%s timing_ms=%s recheck_ms=%.1f error=%s",
                    side,
                    method,
                    result["motion_id"],
                    initial_status,
                    result["status"],
                    result.get("plateau"),
                    result.get("hold_sent", False),
                    result.get("timing_ms"),
                    (time.monotonic() - received) * 1000,
                    result.get("error"),
                )
            if (
                result["status"] == "execution_unknown"
                or result["command_sent"] is None
                or not result.get("control", {}).get("ready")
            ):
                self.allow_motion = False
            elif result["command_sent"] is True:
                self._contacts.pop(side, None)
                if not result.get("feedback") or not (
                    result["ok"] or result["status"] == "stationary_partial"
                ):
                    return result
                feedback = result["feedback"]
                opening = feedback["gripper_position_rad"]
                if (
                    method == "set_gripper"
                    and params["mode"] == "close"
                    and result["status"] == "stationary_contact"
                ):
                    self._contacts[side] = _Contact(
                        result["control"]["token"], opening, closed_rad
                    )
                elif (
                    method == "move_interpolated_pose"
                    and contact
                    and contact_valid
                    and contact.stable(opening, reading["gripper_open_rad"])
                ):
                    self._contacts[side] = replace(
                        contact, token=result["control"]["token"]
                    )
            return result
        except (Exception, KeyboardInterrupt):
            self.allow_motion = False
            raise
        finally:
            self.after_s = time.monotonic()
