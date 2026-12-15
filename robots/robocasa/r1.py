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

"""RoboCasa PandaOmron mobile-base + lift + arm general-frame RL adapter."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from components.sim.robocasa.calibration import PandaOmron
from components.sim.robocasa.env_server import RoboCasaEnvFacade
from components.tools.r1.actions import ActionBatch, GripperAction, MoveAction
from components.tools.r1.geometry import Coordinates, grasp_axes
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    _clip_norm,
)
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from robots.robocasa.env_client import RoboCasaEnvClient
from rpent.r1.scene import LocalClient
from rpent.tools import ToolResult, tool


class BaseMove(BaseModel):
    """Drive the chassis at a bounded local velocity, then stop."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_base"]
    vx: Annotated[float, Field(ge=-0.35, le=0.35, description="Forward speed in m/s.")]
    vy: Annotated[float, Field(ge=-0.35, le=0.35, description="Leftward speed in m/s.")]
    yaw_rate: Annotated[
        float, Field(ge=-0.5, le=0.5, description="Counterclockwise speed in rad/s.")
    ]
    duration_s: Annotated[float, Field(ge=0.1, le=2)]


class LiftMove(BaseModel):
    """Move only the arm mounting lift."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_lift"]
    delta_m: Annotated[
        float, Field(ge=-0.25, le=0.25, description="Relative lift height in metres.")
    ]
    duration_s: Annotated[float, Field(ge=0.1, le=5)] = 3


MobileAction = Annotated[
    MoveAction | GripperAction | BaseMove | LiftMove, Field(discriminator="action")
]


class MobileBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[MobileAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K ordered move_base, move_lift, move_to or set_gripper items. Each item controls one component. An arm target uses the selected coordinate convention at the start of its item. In general coordinates the mount follows the base and lift; supply the target for the frame after each preceding item. Motion partial, gripper timeout, error, success or truncation stops the remaining list, while set_gripper contact partial (blocked/opening_differs/binary_gripper) continues to the next item. Set observe to a camera name or "all" to capture RGB after the batch (default "none").

        Args:
            actions: Ordered list, at most the configured K.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)


class RoboCasaPrimitives(CartesianServoMixin, RecordedPerception):
    """Dynamic mounting coordinates with native grip_site, mobile base, and lift."""

    action_batch = MobileBatch
    merge_action_result_fields = True
    cameras = ("agentview", "agentview_right", "wrist")
    BASE_LIMITS = np.array([0.35, 0.35, 0.5], dtype=float)

    def __init__(
        self,
        *,
        env: RoboCasaEnvClient,
        control: PandaOmron,
        sam3_client: Any = None,
        state: Any = None,
        check_cancelled,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
        )
        self._config = ControlConfig()
        self.control = control
        self._open_gap = control.max_gap
        self._hold_opening = self._opening()
        self._refresh_coordinates()
        self._save_artifact("coordinates.json", self._coordinates_metadata(), None)

    def native_success(self) -> bool:
        self._success |= bool(self.env.check_success())
        return self._success

    def _finger_gap(self) -> float:
        return float(np.abs(self.env.gripper_qpos).sum())

    def _opening(self) -> float:
        return min(1.0, self._finger_gap() / self._open_gap)

    def _measure_native(self) -> Measurement:
        self._control = self.control.coordinate_calibration()
        return Measurement(
            np.asarray(self._control["site_xyz"], dtype=np.float64),
            np.asarray(self._control["site_rotation"], dtype=np.float64),
            self._opening(),
        )

    def _refresh_coordinates(self) -> Measurement:
        native = self._measure_native()
        coordinates = Coordinates.from_control(self._control)
        if previous := getattr(self, "coordinates", None):
            coordinates = coordinates.after(previous)
        self.coordinates = coordinates
        self.tool_rotation = grasp_axes(
            self._control["jaw_slide_axes_site"][0],
            self._control["wrist_to_site_in_site"],
        )
        return Measurement(
            self.coordinates.points(native.xyz),
            self.coordinates.orientation(native.rotation @ self.tool_rotation),
            native.opening,
        )

    def refresh_coordinates(self) -> None:
        self._refresh_coordinates()

    def _coordinates_metadata(self) -> dict[str, Any]:
        metadata = {
            **self.coordinates.metadata(),
            "support_surface_kind": self._control.get("support_surface_kind"),
            "support_surface_source": self._control.get("support_surface_source"),
            "lift_m": round(float(self._control["lift_m"]), 6)
            if "lift_m" in self._control
            else None,
            "site_world_m": np.asarray(self._control["site_xyz"], dtype=float).tolist(),
        }
        if "jaw_slide_axes_site" in self._control:
            metadata["jaw_slide_axes_site"] = np.asarray(
                self._control["jaw_slide_axes_site"], dtype=float
            ).tolist()
        return metadata

    def jaw_mm(self) -> float:
        return round(max(0.0, self._finger_gap()) * 1000.0, 1)

    def robot_state(self) -> dict[str, Any]:
        measured = self._refresh_coordinates()
        return {
            **measured.state(),
            "finger_gap_m": round(self._finger_gap(), 5),
            "lift_m": round(float(self._control["lift_m"]), 4),
            "env_steps": self.env_steps,
        }

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        rgb, depth = self.env.render_camera(camera, depth=True)
        meta = self.env.get_camera_meta(camera)
        # The main client flips both arrays to top-down order. Mask the depth
        # values the renderer clipped at either plane before back-projection.
        near, far = meta["depth_near"], meta["depth_far"]
        depth = np.asarray(depth)
        valid = (
            np.isfinite(depth)
            & (depth > near * (1.0 + 1e-4))
            & (depth < far * (1.0 - 1e-5))
        )
        return (
            rgb,
            np.where(valid, depth, np.nan),
            {**meta, "intrinsic_K": meta["intrinsic"]},
        )

    def _hold_grip(self):
        return float(np.clip(4 * (self._opening() - self._hold_opening), -1, 1))

    def _step(self, action: np.ndarray) -> None:
        self._check_cancelled()
        if self.env_steps >= self._max_episode_steps:
            return
        self.env.step(self.control.action(arm=action[:6], grip=self._hold_grip()))
        self.env_steps += 1

    def _pose_action(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        position = xyz - current.xyz
        angle = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        action = np.zeros(7)
        action[:3] = _clip_norm(position, self._config.position_step_m)
        action[3:6] = _clip_norm(angle, self._config.rotation_step_rad)
        return action, float(np.linalg.norm(position)), float(np.linalg.norm(angle))

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Servo the grip_site toward an absolute world pose, without collision avoidance."""
        return self._run_move_to(xyz=xyz, orientation_rpy=orientation_rpy)

    def set_gripper(self, opening: float) -> ToolResult:
        """Drive the gripper to a normalized opening while holding the current pose."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        self._hold_opening = float(opening)
        return self._run_set_gripper(
            opening,
            extra_result_fn=lambda: {"opening": round(self._opening(), 3)},
        )

    def _mobility_state(self):
        self._refresh_coordinates()
        return (
            np.asarray(self._control["mobile_base_xyz"], dtype=float).copy(),
            Rotation.from_matrix(self._control["mobile_base_rotation"]),
            self.coordinates.origin.copy(),
        )

    def _mobile_step(
        self, velocity=None, lift: float = 0.0, *, check_cancelled: bool = True
    ) -> None:
        if check_cancelled:
            self._check_cancelled()
        if self.env_steps >= self._max_episode_steps:
            return
        self.env.step(
            self.control.action(velocity=velocity, lift=lift, grip=self._hold_grip())
        )
        self.env_steps += 1

    def _mobility_delta(self, before):
        after = self._mobility_state()
        initial_frame = before[1].inv()
        displacement = initial_frame.apply(after[0] - before[0])
        forward = (initial_frame * after[1]).as_matrix()[:, 0]
        yaw = float(np.arctan2(forward[1], forward[0]))
        return displacement, yaw, float(after[2][2] - before[2][2])

    def _mobility_feedback(self, motion, start_steps, request, reason):
        displacement, yaw, height_change = motion
        return {
            "status": "reached" if reason == "completed" else "partial",
            "reason": reason,
            "requested": request,
            "displacement_initial_base_m": np.round(displacement, 4).tolist(),
            "yaw_change_rad": round(yaw, 4),
            "mount_height_change_m": round(height_change, 4),
            "executed_steps": self.env_steps - start_steps,
            "executed_duration_s": round(
                (self.env_steps - start_steps) / self.control.frequency, 4
            ),
            "env_steps": self.env_steps,
        }

    def move_base(
        self,
        vx: float = 0,
        vy: float = 0,
        yaw_rate: float = 0,
        duration_s: float = 1,
    ) -> ToolResult:
        """Move the mobile base at bounded velocity in its current local frame, then stop."""
        physical = np.asarray([vx, vy, yaw_rate], dtype=float)
        cfg = self.control.parts["base"]
        if (
            not np.isfinite(physical).all()
            or not np.isfinite(duration_s)
            or not 0.1 <= duration_s <= 2
            or np.any(np.abs(physical) > self.BASE_LIMITS)
            or np.any(physical < cfg.actuator_min)
            or np.any(physical > cfg.actuator_max)
        ):
            return ToolResult(
                data={"error": "Invalid mobile-base velocity or duration"}
            )
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        before, start_steps = self._mobility_state(), self.env_steps
        requested_steps = max(2, round(duration_s * self.control.frequency))
        count = min(requested_steps, self._max_episode_steps - self.env_steps)
        reason, drive_steps = "completed", 0
        try:
            for _ in range(max(0, count - 1)):
                if self.ended:
                    reason = "episode_ended"
                    break
                self._mobile_step(physical)
                drive_steps += 1
        finally:
            if not self.ended and self.env_steps < self._max_episode_steps:
                self._mobile_step(check_cancelled=False)
        if self.ended:
            reason = "episode_ended" if self.native_success() else "budget_exhausted"
        elif count < requested_steps:
            reason = "budget_exhausted"
        motion = self._mobility_delta(before)
        displacement, yaw, _ = motion
        result = self._mobility_feedback(
            motion,
            start_steps,
            {"vx": vx, "vy": vy, "yaw_rate": yaw_rate, "duration_s": duration_s},
            reason,
        )
        duration = drive_steps / self.control.frequency
        expected_yaw = yaw_rate * duration
        half_yaw = expected_yaw / 2
        velocity = Rotation.from_euler("z", half_yaw).apply([vx, vy, 0])[:2]
        expected_xy = duration * np.sinc(half_yaw / np.pi) * velocity
        residual_xy = expected_xy - displacement[:2]
        expected_distance = float(np.linalg.norm(expected_xy))
        translation_error = float(np.linalg.norm(residual_xy))
        yaw_error = expected_yaw - yaw
        result["translation_error_m"] = round(translation_error, 4)
        result["translation_shortfall_m"] = round(
            float(residual_xy @ expected_xy) / expected_distance
            if expected_distance
            else 0.0,
            4,
        )
        result["yaw_shortfall_rad"] = round(float(np.sign(expected_yaw) * yaw_error), 4)
        if reason == "completed":
            result["status"] = "commanded"
            if translation_error > max(0.05, expected_distance * 0.25) or abs(
                yaw_error
            ) > max(0.0524, abs(expected_yaw) * 0.25):
                result.update(status="partial", reason="limited_motion")
        return ToolResult(data=result)

    def move_lift(
        self,
        delta_m: float,
        duration_s: float = 3,
    ) -> ToolResult:
        """Raise or lower the arm's mounting support relative to its current measured height."""
        if (
            not np.isfinite([delta_m, duration_s]).all()
            or not -0.25 <= delta_m <= 0.25
            or not 0.1 <= duration_s <= 5
        ):
            return ToolResult(data={"error": "Invalid lift displacement or duration"})
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        before, start_steps = self._mobility_state(), self.env_steps
        target = before[2][2] + delta_m
        count = min(
            max(2, round(duration_s * self.control.frequency)),
            self._max_episode_steps - self.env_steps,
        )
        reason, previous, still = "motion_budget", before[2][2], 0
        cfg = self.control.parts["torso"]
        try:
            for _ in range(max(0, count - 1)):
                if self.ended:
                    reason = "episode_ended"
                    break
                height = self._mobility_state()[2][2]
                error = target - height
                if abs(error) <= 0.004:
                    reason = "completed"
                    break
                still = still + 1 if abs(height - previous) < 0.0002 else 0
                previous = height
                if still >= 12:
                    reason = "blocked_or_joint_limit"
                    break
                low, high = float(cfg.output_min[0]), float(cfg.output_max[0])
                self._mobile_step(
                    lift=float(np.clip(error, max(low, -0.025), min(high, 0.025)))
                )
        finally:
            if not self.ended and self.env_steps < self._max_episode_steps:
                self._mobile_step(check_cancelled=False)
        motion = self._mobility_delta(before)
        height_error = delta_m - motion[2]
        if self.ended:
            reason = "episode_ended" if self.native_success() else "budget_exhausted"
        elif abs(height_error) <= 0.004:
            reason = "completed"
        elif reason == "completed":
            reason = "outside_tolerance_after_stop"
        result = self._mobility_feedback(
            motion, start_steps, {"delta_m": delta_m, "duration_s": duration_s}, reason
        )
        result["height_error_m"] = round(height_error, 4)
        return ToolResult(data=result)


@contextmanager
def open_episode(
    task: dict[str, Any], *, max_episode_steps: int = 10000, cache=None, **options: Any
) -> Iterator[R1Toolkit]:
    """Use the existing RoboCasa facade. A new seed gets a new kitchen."""
    name = task.get("task_name")
    split = task.get("split", "target")
    seed = task.get("seed")
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Expected a RoboCasa task_name and seed")
    if cache is not None:
        cache.close()
    with closing(
        RoboCasaEnvFacade(name, split=split, seed=seed, camera_h=1024, camera_w=1024)
    ) as facade:
        env = RoboCasaEnvClient(
            LocalClient(facade), expected_meta=facade.get_env_meta()
        )
        with bind_episode(
            RoboCasaPrimitives,
            env,
            Path(__file__).parent / "prompts" / "r1.md",
            init_state_id=seed,
            max_episode_steps=max_episode_steps,
            primitive_options={"control": PandaOmron(facade.env)},
            **options,
        ) as kit:
            yield kit
