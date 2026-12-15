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

"""Measured RoboLab contact-pad TCP control and RGB-D episode observations."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.tools.r1.geometry import (
    Coordinates,
    grasp_axes,
    quaternion_wxyz,
    rotation_from_wxyz,
)
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.servo import (
    CartesianServoMixin,
    _clip_norm,
)
from components.tools.r1.servo import (
    ControlConfig as _ControlConfig,
)
from components.tools.r1.servo import (
    Measurement as _Measurement,
)
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from robots.robolab.absolute_ik import CAMERAS, RoboLabEpisodeRuntime
from rpent.r1.scene import SceneCache
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled


class RoboLabPrimitives(CartesianServoMixin, RecordedPerception):
    """Servo the measured pad midpoint with the native DROID flange controller."""

    cameras = CAMERAS
    defer_unrecorded_capture = True

    def __init__(
        self,
        *,
        env: Any,
        sam3_client: Any = None,
        state: Any = None,
        check_cancelled: Callable[[], None],
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        self._config = _ControlConfig()
        metadata = env.get_env_meta()
        env_cameras = metadata.get("cameras")
        if env_cameras:
            self.cameras = tuple(str(c) for c in env_cameras)
        self._native_max_episode_steps: int | None = metadata.get(
            "native_max_episode_steps"
        )
        limits = (
            max_episode_steps,
            metadata.get("max_episode_steps"),
        )
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=min(limit for limit in limits if limit is not None),
            record_artifacts=record_artifacts,
            segment_min_score=self._config.segment_min_score,
        )
        calibration = self.env.coordinate_calibration()
        self.coordinates = Coordinates.from_control(calibration)
        self.tool_rotation = grasp_axes(
            calibration["left_to_right_in_flange"],
            calibration["flange_to_tcp_in_flange"],
        )
        self._progress_score: float = 0.0
        self._accept_motion(self.env.get_motion_state())
        self._opening_target = float(self._motion["opening"] >= 0.5)
        self._save_artifact("environment.json", metadata, None)
        self._save_artifact(
            "coordinates.json",
            {
                **self.coordinates.metadata(),
                "calibration": calibration,
                "tool_rotation_to_native_flange": self.tool_rotation.tolist(),
            },
            None,
        )

    def _accept_motion(self, motion: dict[str, Any]) -> None:
        self._motion = motion
        self._status = motion["status"]
        self.env_steps = int(self._status["step"])
        self._success |= bool(self._status["success"])
        if self._status.get("env_end_reason") == "physics_diverged":
            self._progress_score = 0.0
            return
        raw_score = self._status.get("score")
        if raw_score is not None:
            try:
                val = float(raw_score)
                if np.isfinite(val):
                    self._progress_score = float(np.clip(val, 0.0, 1.0))
            except (TypeError, ValueError):
                pass

    def _abnormally_terminated(self) -> bool:
        if self._success:
            return False
        if self.infrastructure_error is not None:
            return True
        if self._status.get("env_end_reason") == "physics_diverged":
            return True
        return bool(self._status.get("terminated")) and not bool(
            self._status.get("truncated")
        )

    def native_success(self) -> bool:
        return self._success

    def progress(self) -> float | None:
        if self._success:
            return 1.0
        if self._abnormally_terminated():
            return 0.0
        return self._progress_score

    @property
    def ended(self) -> bool:
        return (
            self.infrastructure_error is not None
            or self._status["terminated"]
            or self._status["truncated"]
            or self.env_steps >= self._max_episode_steps
        )

    def _measure_native(self) -> _Measurement:
        return _Measurement(
            np.asarray(self._motion["flange_world_xyz"], dtype=np.float64),
            rotation_from_wxyz(self._motion["flange_quaternion_wxyz"]).as_matrix(),
            self._motion["opening"],
        )

    def _tcp_world(self) -> np.ndarray:
        return np.asarray(self._motion["tcp_world_xyz"], dtype=np.float64)

    def _site_target(
        self, target: np.ndarray, rotation: np.ndarray, current: _Measurement
    ) -> np.ndarray:
        # Use step-clipped intermediate rotation so large pure rotations pivot
        # around the TCP rather than swinging along a 3-4 cm chord.
        rotvec = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        step_rot = (
            Rotation.from_rotvec(
                _clip_norm(rotvec, self._config.rotation_step_rad)
            ).as_matrix()
            @ current.rotation
        )
        offset = current.rotation.T @ (self._tcp_world() - current.xyz)
        return target - step_rot @ offset

    def measure(self) -> _Measurement:
        """Read the pad midpoint and grasp orientation in general coordinates."""
        current = self._measure_native()
        return _Measurement(
            self.coordinates.points(self._tcp_world()),
            self.coordinates.orientation(current.rotation @ self.tool_rotation),
            current.opening,
        )

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        """Combine the simulator verdict and the toolkit step budget."""
        is_diverged = self._status.get("env_end_reason") == "physics_diverged"
        terminated = self.native_success() or (
            self._abnormally_terminated() and not is_diverged
        )
        truncated = not terminated and (
            bool(state.get("truncated")) or self.env_steps >= self._max_episode_steps
        )
        return {"terminated": terminated, "truncated": truncated}

    def jaw_mm(self) -> float:
        pads = np.asarray(self._motion["pad_centres_world_m"], dtype=np.float64)
        return round(float(np.linalg.norm(pads[0] - pads[1])) * 1000.0, 1)

    def model_robot_state(self) -> dict[str, Any]:
        state = self.robot_state()
        state.pop("finger_gap_m", None)
        return state

    def robot_state(self) -> dict[str, Any]:
        pads = np.asarray(self._motion["pad_centres_world_m"])
        state = {
            **self.measure().state(),
            "finger_gap_m": round(float(np.linalg.norm(pads[0] - pads[1])), 5),
            "env_steps": self.env_steps,
            "max_episode_steps": self._max_episode_steps,
            "native_max_episode_steps": self._native_max_episode_steps,
            "truncated": self._status["truncated"],
            **({"state_stale": True} if self.infrastructure_error else {}),
        }
        return {**state, **self.terminal_flags(state)}

    def _fail(self, error: Exception, *, execution_uncertain: bool) -> None:
        self._record_infrastructure_error(
            error, execution_uncertain=execution_uncertain
        )

    def _step(self, action: np.ndarray) -> None:
        self._check_cancelled()
        try:
            feedback = self.env.step_to(
                action[:3],
                action[3:],
                self._opening_target,
                expected_step=self.env_steps,
            )
            self._accept_motion(feedback)
        except ToolCancelled:
            raise
        except Exception as error:
            self._fail(error, execution_uncertain=True)
            raise

    def _pose_action(
        self, current: _Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        offset = xyz - current.xyz
        rotvec = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        target_xyz = current.xyz + _clip_norm(offset, self._config.position_step_m)
        axes = (
            Rotation.from_rotvec(
                _clip_norm(rotvec, self._config.rotation_step_rad)
            ).as_matrix()
            @ current.rotation
        )
        return (
            np.r_[target_xyz, quaternion_wxyz(Rotation.from_matrix(axes))],
            float(np.linalg.norm(offset)),
            float(np.linalg.norm(rotvec)),
        )

    def _move_world_pose(self, target: np.ndarray, goal: np.ndarray) -> ToolResult:
        """Servo the pad midpoint by recomputing the flange target each step."""
        return self._run_world_pose_servo(
            target,
            goal,
            check_ended_first=True,
            tcp_world_fn=self._tcp_world,
            site_target_fn=self._site_target,
        )

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Move the grasp TCP to absolute xyz in metres and fixed-axis XYZ RPY in radians."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            raise ValueError("move_to needs xyz, orientation_rpy, or both")
        current = self._measure_native()
        target = (
            self._tcp_world().copy()
            if xyz is None
            else self.coordinates.world_position(np.asarray(xyz))
        )
        goal = (
            current.rotation
            if orientation_rpy is None
            else self.coordinates.world_orientation(
                Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            )
            @ self.tool_rotation.T
        )
        return self._move_world_pose(target, goal)

    def set_gripper(self, opening: float) -> ToolResult:
        """Hold the TCP pose and drive the binary gripper."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        config = self._config
        opening_target = float(opening >= 0.5)
        start = self._measure_native()
        already_reached = (
            self._opening_target == opening_target
            and abs(start.opening - opening_target) <= config.opening_tolerance
            and abs(start.opening - opening) <= config.opening_tolerance
        )
        self._check_cancelled()
        self._opening_target = opening_target
        target = self._tcp_world().copy()
        previous = start.opening
        start_step = self.env_steps
        still = 0
        reason = None if already_reached else "max_steps"
        for _ in range(0 if already_reached else config.max_gripper_steps):
            if self.ended:
                reason = self._ended_reason()
                break
            current = self._measure_native()
            action, _, _ = self._pose_action(
                current,
                self._site_target(target, start.rotation, current),
                start.rotation,
            )
            self._step(action)
            if self.ended:
                reason = self._ended_reason()
                break
            measured = self.measure()
            still = (
                still + 1
                if abs(measured.opening - previous) < config.settle_opening
                else 0
            )
            previous = measured.opening
            if still >= config.settle_steps:
                at_opening = (
                    abs(measured.opening - self._opening_target)
                    <= config.opening_tolerance
                )
                if self._opening_target == 0 and not at_opening:
                    reason = "blocked"
                    break
                tcp_distance = np.linalg.norm(self._tcp_world() - target)
                if at_opening and tcp_distance <= config.position_tolerance_m:
                    reason = (
                        None
                        if abs(measured.opening - opening) <= config.opening_tolerance
                        else "binary_gripper"
                    )
                    break
        measured = self.measure().opening
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "opening": round(measured, 3),
                "opening_error": round(opening - measured, 3),
                "env_steps": self.env_steps - start_step,
            }
        )

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Read a named RoboLab camera at the acknowledged native step."""
        if camera not in self.cameras:
            raise ValueError(f"available cameras: {self.cameras}")
        return self._capture((camera,))[camera]

    def capture_all(self) -> dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        """Acquire the two RGB-D frames together at the acknowledged native step."""
        return self._capture(self.cameras)

    def _capture(
        self, cameras: Sequence[str]
    ) -> dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        if self.infrastructure_error is not None:
            raise RuntimeError("RoboLab observation unavailable after native failure")
        try:
            observation = self.env.get_obs()
            if observation["status"]["step"] != self.env_steps:
                raise RuntimeError("RoboLab advanced outside the acknowledged action")
            return {
                camera: self._camera_capture(observation["vision"][camera])
                for camera in cameras
            }
        except ToolCancelled:
            raise
        except Exception as error:
            self._fail(error, execution_uncertain=False)
            raise

    def _camera_capture(
        self, frame: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        depth = np.asarray(frame["distance_to_image_plane"], dtype=np.float32)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
        intrinsics = np.asarray(frame["intrinsic_matrix"])
        # Convert the simulator's OpenGL camera axes to the pinhole convention
        # used by the shared projector: +X right, +Y down, +Z forward.
        transform = np.asarray(frame["camera_to_world"]) @ np.diag([1, -1, -1, 1])
        calibration = {
            "intrinsic_K": intrinsics.tolist(),
            "extrinsic_cam2world": transform.tolist(),
            "camera_axes": "+X right, +Y down, +Z forward",
            "raw_point_map_frame": "sim_world",
            "raw_point_map_unit": "m",
            "env_steps": self.env_steps,
        }
        return (
            np.asarray(frame["color"]).copy(),
            np.asarray(depth, dtype=np.float32),
            calibration,
        )


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    cache: SceneCache | None = None,
    max_episode_steps: int = 10000,
    render_quality: str = "fast",
    **options: Any,
) -> Iterator[R1Toolkit]:
    """Use the native absolute-IK controller and seed the benchmark verifier."""
    name, seed = task["task_name"], task["seed"]
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Expected a RoboLab task class and a nonnegative integer seed")

    def create():
        return RoboLabEpisodeRuntime(render_quality=render_quality)

    with (
        cache.use(render_quality, create)
        if cache is not None
        else closing(create()) as runtime
    ):
        scene = runtime.open_episode(
            task=name,
            seed=seed,
            max_episode_steps=max_episode_steps,
            save_dir=None,
            shoulder_camera=task.get("shoulder_camera"),
            randomize_shoulder_camera=task.get("randomize_shoulder_camera", False),
        )
        with bind_episode(
            RoboLabPrimitives,
            scene,
            Path(__file__).parent / "r1.md",
            init_state_id=seed,
            max_episode_steps=max_episode_steps,
            cache=cache,
            **options,
        ) as toolkit:
            yield toolkit
        if runtime.failed:
            raise RuntimeError(
                "Native DROID controller diverged. Restart this simulator."
            )
