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

"""Expose the ARX robot through RPent's standard tools."""

from __future__ import annotations

from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.motion import Position, Quaternion, Waypoints
from robots.arx5.observation import (
    ARMS,
    Arm,
    Camera,
    PoseError,
    ground_surface,
    pose_matrix,
)
from robots.arx5.thresholds import (
    BASELINE,
    CARTESIAN_FINAL,
    GRIPPER_STABLE_RAD,
    REPLAN_PATH_M,
    REPLAN_ROTATION_RAD,
    from_observation,
)
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool

if TYPE_CHECKING:
    from pathlib import Path

    from components.models.molmo.client import MolmoClient
    from robots.arx5.env_client import Arx5EnvClient
    from robots.arx5.observation import ArxConfig, SnapshotClient
    from rpent.dashboard.events import DashboardEventSink


class Arx5Toolkit(Toolkit):
    """Dispatch one arm at a time using the calibrated table frame."""

    def __init__(
        self,
        *,
        clients: dict[Arm, Arx5EnvClient],
        snapshots: SnapshotClient,
        molmo: MolmoClient,
        config: ArxConfig,
        task_language: str = "",
        only_arm: Arm | None = None,
        output_dir: Path,
        dashboard_events: DashboardEventSink,
    ) -> None:
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(output_dir),
            memory=None,
            action_model_available=False,
        )
        self._task_language = task_language
        self._only_arm = only_arm
        self._contacts: dict[Arm, tuple[str, float]] = {}
        self._stopped_direction: dict[Arm, np.ndarray] = {}
        self._clients = clients
        self._snapshots = snapshots
        self._molmo = molmo
        self._offset = np.asarray(config.j6_to_tcp_m)
        self._table_from_base = {
            name: np.asarray(config.arms[name].table_from_base) for name in ARMS
        }
        self._snapshot = None
        self._view_lock = Lock()
        self.add_tools(
            (
                self.observe,
                self.ground,
                self.move_pose,
                self.move_delta,
                self.move_path,
                self.set_gripper,
            )
        )

    def _boundary(self, *, refresh: bool = False, after_s: float | None = None):
        with self._view_lock:
            if refresh or self._snapshot is None:
                self._snapshot = None
                self._snapshot = self._snapshots.capture(after_s=after_s)
            return self._snapshot

    def _snapshot_state(self, snapshot) -> dict:
        arms = {}
        for side, feedback in snapshot.poses.items():
            reading = feedback["state"]
            table_from_base = self._table_from_base[side]
            pose = table_from_base @ pose_matrix(reading)
            arms[side] = {
                "tcp_xyz": (pose @ [*self._offset, 1.0])[:3].tolist(),
                "quaternion_xyzw": Rotation.from_matrix(pose[:3, :3])
                .as_quat()
                .tolist(),
                "frame": "table",
                "gripper_position_rad": reading["gripper_position_rad"],
                "base_negative_x_world": (-table_from_base[:3, 0]).tolist(),
                "controller_ready": bool(feedback.get("control", {}).get("ready")),
                "motion_limits": feedback.get("motion_limits", {}),
            }
        return {
            "task": self._task_language,
            "observation_id": snapshot.observation_id,
            "arms": arms,
        }

    def _ordered_views(self, views):
        """Keep the same primary and wrist views for reference and live images."""
        if self._only_arm != "right":
            return views
        metadata, images = views
        order = sorted(
            range(len(metadata)), key=lambda i: metadata[i]["camera"] == "left_wrist"
        )
        return [metadata[i] for i in order], [images[i] for i in order]

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Read the three camera views and table-frame TCP positions."""
        snapshot = self._boundary()
        metadata, images = self._ordered_views(snapshot.images())
        return ToolResult(
            data={"state": self._snapshot_state(snapshot), "images": metadata},
            images=images,
        )

    @tool(readonly=True)
    def ground(self, query: str, camera: Camera = "head") -> ToolResult:
        """Locate a surface in the calibrated table frame using the current observation.

        Args:
            query: Describe one visible surface point.
            camera: Head, left wrist, or right wrist RGB view for pointing.
        """
        return ToolResult(
            data=ground_surface(self._boundary(), self._molmo, query, camera)
        )

    def _before(self, arm: Arm) -> dict | ToolResult:
        if self._only_arm and arm != self._only_arm:
            return ToolResult(
                data={
                    "status": "arm_disabled",
                    "ok": False,
                    "error": "arm_disabled",
                    "command_sent": False,
                }
            )
        snapshot = self._boundary()
        readings = {side: self._clients[side].observe() for side in ARMS}
        for side, reading in readings.items():
            actual = reading["state"]
            expected = snapshot.j6[side]
            thresholds = from_observation(reading)
            displacement = np.linalg.norm(
                np.subtract(actual["tcp_xyz_m"], expected["tcp_xyz_m"])
            )
            turn = (
                Rotation.from_quat(actual["tcp_quaternion_xyzw"])
                * Rotation.from_quat(expected["tcp_quaternion_xyzw"]).inv()
            ).magnitude()
            if (
                not 0 <= actual["observed_at_s"] - expected["observed_at_s"] <= 45
                or displacement > thresholds.observation_m
                or turn > thresholds.observation_rad
                or np.max(np.abs(actual["joint_velocities_rad_s"])) > 0.08
            ):
                return ToolResult(
                    data={
                        "status": "stale_observation",
                        "error": f"Replan from a fresh observation of {side}",
                        "command_sent": False,
                        "ok": False,
                    }
                )
        return readings[arm]

    def _partial_check(self, arm, before, travel, orientation):
        """Check progress against the same straight J6 path and wrist arc as the server."""
        start = before["state"]
        length = np.linalg.norm(travel)
        if length <= CARTESIAN_FINAL.final_j6_m:
            return None
        opening = start["gripper_position_rad"]
        opened, closed = before["gripper_open_rad"], before["gripper_closed_rad"]
        endpoint = min((opened, closed), key=lambda end: abs(end - opening))
        contact = self._contacts.get(arm)
        if abs(endpoint - opening) > BASELINE.gripper_endpoint_rad and (
            not contact
            or contact[0] != before["control"]["token"]
            or abs(opening - contact[1]) > 0.15
        ):
            return None
        origin = np.asarray(start["tcp_xyz_m"])
        initial = Rotation.from_quat(start["tcp_quaternion_xyzw"])
        turn = (orientation * initial.inv()).as_rotvec()

        anchor = None

        def on_path(state):
            nonlocal anchor
            actual = np.asarray(state["tcp_xyz_m"])
            fraction = np.dot(actual - origin, travel) / length**2
            grip = state["gripper_position_rad"]
            if not (
                BASELINE.min_step_m <= fraction * length < length
                and np.max(np.abs(state["joint_velocities_rad_s"]))
                <= BASELINE.stationary_rad_s
                and abs(grip - opening) <= GRIPPER_STABLE_RAD
            ):
                return False
            if abs(endpoint - opening) <= BASELINE.gripper_endpoint_rad:
                if abs(grip - endpoint) > BASELINE.gripper_endpoint_rad:
                    return False
            elif (
                not closed + BASELINE.gripper_endpoint_rad
                < grip
                < opened - BASELINE.gripper_endpoint_rad
            ):
                return False
            measured = Rotation.from_quat(state["tcp_quaternion_xyzw"])
            if anchor is None:
                anchor = actual, measured, grip
            elif (
                np.linalg.norm(actual - anchor[0]) > BASELINE.model_feedback_m
                or (measured * anchor[1].inv()).magnitude() > BASELINE.rotation_rad
                or abs(grip - anchor[2]) > GRIPPER_STABLE_RAD
            ):
                return False
            rotation = Rotation.from_rotvec(turn * fraction) * initial
            waypoint = origin + fraction * travel + rotation.apply(self._offset)
            error = PoseError.measure(state, waypoint, rotation, self._offset)
            return (
                max(error.tcp_m, error.j6_m) <= REPLAN_PATH_M
                and np.deg2rad(error.angle_deg) <= REPLAN_ROTATION_RAD
            )

        return on_path

    def _command(self, arm, action, before, *, target=None, orientation=None, **params):
        self.raise_if_cancelled()
        client = self._clients[arm]
        recheck_limits = from_observation(before, cartesian=target is not None)

        def pose_error(state: dict) -> PoseError:
            return PoseError.measure(state, target, orientation, self._offset)

        stopped = self._stopped_direction.get(arm)
        origin = np.asarray(before["state"]["tcp_xyz_m"])
        travel = None
        if target is not None:
            travel = target - orientation.apply(self._offset) - origin
        if stopped is not None:
            # A fresh plan may retreat. A new cell alone cannot authorize
            # continuing into a possible obstruction or closing on it.
            blocked = params.get("mode") == "close"
            if travel is not None:
                offsets = (
                    np.asarray(params["waypoints"]) - origin
                    if action == "move_path"
                    else travel
                )
                blocked = np.any(offsets @ stopped > 1e-9)
            if blocked:
                return ToolResult(
                    data={
                        "status": "blocked_path",
                        "ok": False,
                        "command_sent": False,
                        "error": "Stopped short. Replan a retreat before closing or moving farther.",
                    }
                )
        partial = None
        if action in {"move_delta", "move_interpolated_pose"} and before.get(
            "motion_limits", {}
        ).get("partial_recheck"):
            partial = self._partial_check(arm, before, travel, orientation)
            if partial is not None:
                params["partial_recheck"] = True
        result = client.command(action, before, **params)
        if result["status"] == "not_reached":
            start = monotonic()
            self.raise_if_cancelled()
            result = client.recheck(
                result,
                stationary_partial=partial,
                pose_reached=(lambda state: pose_error(state).within(recheck_limits))
                if target is not None
                else None,
                gripper_mode=params.get("mode"),
                opening_before=before["state"]["gripper_position_rad"],
                gripper_limits=(
                    before["gripper_open_rad"],
                    before["gripper_closed_rad"],
                ),
            )
            result.setdefault("timing_ms", {})["recheck"] = (monotonic() - start) * 1000
        feedback = result.get("feedback")
        if result.get("command_sent") is True:
            contact = self._contacts.pop(arm, None)
            if feedback and (result["ok"] or result["status"] == "stationary_partial"):
                token = result["control"]["token"]
                grip = feedback["gripper_position_rad"]
                if result["status"] == "stationary_contact":
                    self._contacts[arm] = (token, grip)
                elif (
                    target is not None
                    and contact
                    and contact[0] == before["control"]["token"]
                    and abs(grip - contact[1]) <= 0.15
                ):
                    self._contacts[arm] = (token, contact[1])
                if result["status"] == "stationary_partial":
                    self._stopped_direction[arm] = travel / np.linalg.norm(travel)
                elif stopped is not None and target is not None:
                    actual = np.asarray(feedback["tcp_xyz_m"]) - origin
                    if actual @ stopped <= -BASELINE.min_step_m:
                        del self._stopped_direction[arm]
        receipt = {**result, "arm": arm}
        receipt.pop("control", None)
        if feedback and target is not None:
            error = pose_error(feedback)
            receipt["tcp_error_mm"] = round(error.tcp_m * 1000, 3)
            receipt["j6_error_mm"] = round(error.j6_m * 1000, 3)
            receipt["orientation_error_deg"] = round(error.angle_deg, 3)
            receipt["goal_reached"] = (
                result["ok"]
                and result.get("goal_reached", True)
                and error.within_tolerance
            )
            if (
                result["ok"]
                and not receipt["goal_reached"]
                and result["status"] in {"completed", "completed_within_tolerance"}
            ):
                receipt["status"] = "completed_with_pose_error"
        if result["status"] in {"operator_cancelled", "operator_stopped"}:
            receipt["interrupted"] = True
        if result["status"] in {"stationary_partial", "completed_ik_half_step"}:
            receipt["replan_required"] = True
        elif not result["ok"]:
            receipt["error"] = result.get("error") or result["status"]
        return ToolResult(
            data=receipt,
            execution_uncertain=result["status"]
            in {"execution_unknown", "operator_stop_unconfirmed", "not_reached"},
        )

    @tool
    def move_pose(
        self, arm: Arm, xyz: Position, quaternion_xyzw: Quaternion | None = None
    ) -> ToolResult:
        """Move the gripper center along a checked trajectory.

        Args:
            arm: Arm to move.
            xyz: Target in the table frame, in metres.
            quaternion_xyzw: Unit orientation in the table frame. Omit to hold
                the current wrist orientation.
        """
        if quaternion_xyzw is not None and not np.isclose(
            np.linalg.norm(quaternion_xyzw), 1.0, rtol=0, atol=1e-6
        ):
            return ToolResult(
                data={
                    "error": "quaternion_xyzw must be unit length",
                    "status": "invalid_quaternion",
                    "command_sent": False,
                    "ok": False,
                }
            )
        before = self._before(arm)
        if isinstance(before, ToolResult):
            return before
        base_from_table = np.linalg.inv(self._table_from_base[arm])
        target = (base_from_table @ [*xyz, 1.0])[:3]
        rotation = Rotation.from_quat(before["state"]["tcp_quaternion_xyzw"])
        if quaternion_xyzw is not None:
            rotation = Rotation.from_matrix(
                base_from_table[:3, :3]
            ) * Rotation.from_quat(quaternion_xyzw)
        return self._command(
            arm,
            "move_interpolated_pose",
            before,
            target=target,
            orientation=rotation,
            xyz=(target - rotation.apply(self._offset)).tolist(),
            quaternion_xyzw=rotation.as_quat().tolist(),
            tool_offset=self._offset.tolist(),
        )

    @tool
    def move_delta(
        self,
        arm: Arm,
        dxyz: Position | None = None,
        rotation_vector_world: Position | None = None,
    ) -> ToolResult:
        """Move relative to the measured gripper center.

        Args:
            arm: Arm to move.
            dxyz: Table-frame translation in metres. Omit for a pure rotation.
            rotation_vector_world: Table-frame rotation vector in radians.
                Omit to hold the current wrist orientation.
        """
        before = self._before(arm)
        if isinstance(before, ToolResult):
            return before
        base_rotation = self._table_from_base[arm][:3, :3].T
        delta = base_rotation @ dxyz if dxyz is not None else np.zeros(3)
        basis = pose_matrix(before["state"])
        target = (basis @ [*self._offset, 1.0])[:3] + delta
        orientation = Rotation.from_matrix(basis[:3, :3])
        if rotation_vector_world is not None and np.any(rotation_vector_world):
            distance = float(np.linalg.norm(delta))
            limits = before.get("motion_limits", {})
            if (
                1e-9
                < distance
                < limits.get("min_step_m", from_observation(before).min_step_m) - 1e-9
            ):
                return ToolResult(
                    data={
                        "error": "Translation is outside the controller limits",
                        "status": "below_minimum_translation",
                        "command_sent": False,
                        "ok": False,
                    }
                )
            orientation = (
                Rotation.from_rotvec(base_rotation @ rotation_vector_world)
                * orientation
            )
            return self._command(
                arm,
                "move_interpolated_pose",
                before,
                target=target,
                orientation=orientation,
                xyz=(target - orientation.apply(self._offset)).tolist(),
                quaternion_xyzw=orientation.as_quat().tolist(),
                tool_offset=self._offset.tolist(),
            )
        return self._command(
            arm,
            "move_delta",
            before,
            target=target,
            orientation=orientation,
            dxyz=delta.tolist(),
        )

    @tool
    def move_path(self, arm: Arm, waypoints: Waypoints) -> ToolResult:
        """Follow checked waypoints while holding wrist orientation.

        Args:
            arm: Arm to move.
            waypoints: Table-frame gripper-center positions in metres.
        """
        before = self._before(arm)
        if isinstance(before, ToolResult):
            return before
        base_from_table = np.linalg.inv(self._table_from_base[arm])
        targets = (
            np.asarray(waypoints) @ base_from_table[:3, :3].T + base_from_table[:3, 3]
        )
        rotation = Rotation.from_quat(before["state"]["tcp_quaternion_xyzw"])
        return self._command(
            arm,
            "move_path",
            before,
            target=targets[-1],
            orientation=rotation,
            waypoints=(targets - rotation.apply(self._offset)).tolist(),
        )

    @tool
    def set_gripper(self, arm: Arm, mode: Literal["open", "close"]) -> ToolResult:
        """Open or close the gripper and return measured feedback.

        Args:
            arm: Arm whose gripper to operate.
            mode: Target endpoint, open or close.
        """
        before = self._before(arm)
        if isinstance(before, ToolResult):
            return before
        return self._command(arm, "set_gripper", before, mode=mode)

    def get_env_state(
        self, *, command: dict, result: dict, elapsed_s: float
    ) -> ToolResult:
        """Record a new camera/pose boundary after an action."""
        feedback = result.get("feedback")
        # The controller and snapshot producer use the same edge monotonic clock.
        stamp = feedback["observed_at_s"] if feedback is not None else None
        snapshot = self._boundary(refresh=True, after_s=stamp)
        state = self._snapshot_state(snapshot)
        meta, images = self._ordered_views(snapshot.images())
        with self.state.record_step(
            state=state, command=command, result=result, elapsed_s=elapsed_s
        ) as step:
            for view, png in zip(meta, images, strict=True):
                self.state.save(f"{view['camera']}.png", png)
        observed = ToolResult(
            data={"state": state, "images": meta, "step": step, "tool_result": result},
            images=images,
        )
        if result.get("replan_required"):
            observed.data.update(status="partial", replan_required=True)
        # Suppress redundant observer replans only for confirmed pre-dispatch failures.
        if result.get("ok") is False and result.get("command_sent") is False:
            observed.data["execution"] = {"ok": False}
        return observed

    def snapshot_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Return the images for the current Lento boundary."""
        return self._ordered_views(self._boundary().images())

    def capture_live_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Sample fresh views without replacing the current action-boundary observation."""
        return self._ordered_views(self._snapshots.live_images())

    def refresh_observation_for_replan(self) -> bool:
        """Refresh the boundary through RPent's standard replan hook."""
        self._boundary(refresh=True)
        return True

    def solved(self) -> bool:
        """An operator task has no separate hardware-native success signal."""
        return False

    def close(self) -> None:
        """Release client transports without stopping borrowed services."""
        try:
            super().close()
        finally:
            self._snapshots.close()
            for client in self._clients.values():
                client.close()
            self._molmo.close()
