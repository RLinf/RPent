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
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.motion import Position, Quaternion, Waypoints
from robots.arx5.observation import ARMS, Arm, Camera, ground_surface, pose_matrix
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool

if TYPE_CHECKING:
    from pathlib import Path

    from components.models.molmo.client import MolmoClient
    from robots.arx5.env_client import Arx5EnvClient
    from robots.arx5.observation import ArxConfig, SnapshotClient
    from rpent.dashboard.events import DashboardEventSink


class _PoseError(NamedTuple):
    tcp_m: float
    j6_m: float
    angle_deg: float

    @property
    def within_tolerance(self) -> bool:
        # Allow roundoff at inclusive limits after frame/quaternion conversion.
        return (
            max(self.tcp_m, self.j6_m) <= 0.005 + 1e-12 and self.angle_deg <= 3 + 1e-12
        )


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
        self._clients = clients
        self._snapshots = snapshots
        self._molmo = molmo
        self._offset = np.asarray(config.j6_to_tcp_m)
        self._table_from_base = {
            name: np.asarray(config.arms[name].table_from_base) for name in ARMS
        }
        self._snapshot = None
        self._view_lock = Lock()
        self.add_tools((
            self.observe,
            self.ground,
            self.move_pose,
            self.move_delta,
            self.move_path,
            self.set_gripper,
        ))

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
            # External archives can carry J6 poses without controller status.
            current = (
                feedback
                if feedback.get("schema") == "rpent.arx5.status.v1"
                else self._clients[side].observe()
            )
            arms[side] = {
                "tcp_xyz": (pose @ [*self._offset, 1.0])[:3].tolist(),
                "quaternion_xyzw": Rotation
                .from_matrix(pose[:3, :3])
                .as_quat()
                .tolist(),
                "frame": "table",
                "gripper_position_rad": reading.get(
                    "gripper_position_rad", current["state"]["gripper_position_rad"]
                ),
                "base_negative_x_world": (-table_from_base[:3, 0]).tolist(),
                "controller_ready": bool(current.get("control", {}).get("ready")),
                "motion_limits": current.get("motion_limits", {}),
            }
        return {
            "task": self._task_language,
            "observation_id": snapshot.observation_id,
            "arms": arms,
        }

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Read the three camera views and table-frame TCP positions."""
        snapshot = self._boundary()
        metadata, images = snapshot.images()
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
        snapshot = self._boundary()
        readings = {side: self._clients[side].observe() for side in ARMS}
        for side, reading in readings.items():
            actual = reading["state"]
            expected = snapshot.j6[side]
            displacement = np.linalg.norm(
                np.subtract(actual["tcp_xyz_m"], expected["tcp_xyz_m"])
            )
            turn = (
                Rotation.from_quat(actual["tcp_quaternion_xyzw"])
                * Rotation.from_quat(expected["tcp_quaternion_xyzw"]).inv()
            ).magnitude()
            if (
                not 0 <= actual["observed_at_s"] - expected["observed_at_s"] <= 45
                or displacement > 0.004
                or turn > 0.035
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

    def _command(self, arm, action, before, *, target=None, orientation=None, **params):
        self.raise_if_cancelled()
        client = self._clients[arm]

        def pose_error(state: dict) -> _PoseError:
            measured = pose_matrix(state)
            center = (measured @ [*self._offset, 1.0])[:3]
            j6_target = target - orientation.apply(self._offset)
            angle = (
                Rotation.from_matrix(measured[:3, :3]) * orientation.inv()
            ).magnitude()
            return _PoseError(
                float(np.linalg.norm(center - target)),
                float(np.linalg.norm(measured[:3, 3] - j6_target)),
                float(np.degrees(angle)),
            )

        result = client.command(action, before, **params)
        if result["status"] == "not_reached":
            result = client.recheck(
                result,
                pose_reached=(lambda state: pose_error(state).within_tolerance)
                if target is not None
                else None,
                gripper_mode=params.get("mode"),
                opening_before=before["state"]["gripper_position_rad"],
                gripper_limits=(
                    before["gripper_open_rad"],
                    before["gripper_closed_rad"],
                ),
            )
        feedback = result.get("feedback")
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
                and result.get("goal_reached") is not False
            ):
                receipt["status"] = "completed_with_pose_error"
        if result["status"] in {"operator_cancelled", "operator_stopped"}:
            receipt["interrupted"] = True
        if not result["ok"]:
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
            return ToolResult(data={"error": "quaternion_xyzw must be unit length"})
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
            if 1e-9 < distance < limits.get("min_step_m", 0.002) - 1e-9:
                return ToolResult(
                    data={"error": "Translation is outside the controller limits"}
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
        meta, images = snapshot.images()
        with self.state.record_step(
            state=state, command=command, result=result, elapsed_s=elapsed_s
        ) as step:
            for camera, frame in snapshot.frames.items():
                self.state.save(f"{camera}.png", frame.rgb)
        return ToolResult(
            data={"state": state, "images": meta, "step": step, "tool_result": result},
            images=images,
        )

    def snapshot_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Return the images for the current Lento boundary."""
        return self._boundary().images()

    def capture_live_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Sample fresh views without replacing the current action-boundary observation."""
        return self._snapshots.capture().images()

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
            for client in self._clients.values():
                client.close()
            self._molmo.close()
