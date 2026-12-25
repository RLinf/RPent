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

import hashlib
import os
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from components.tools.rollout.adapter import BaseRobotAdapter
from components.tools.rollout.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    _clip_norm,
)
from components.tools.rollout.toolkit import (
    RolloutToolkit,
    bind_episode,
    resolve_render_quality,
)
from robots.robolab.absolute_ik import CAMERAS, RoboLabEpisodeRuntime
from rpent.components.env.scene import SceneCache, check_step_limit
from rpent.spatial.calibration import Coordinates, grasp_axes
from rpent.spatial.orientation import (
    quat_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_wxyz,
    rotvec_to_rotmat,
)
from rpent.spatial.projection import valid_depth
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled


class RoboLabPrimitives(CartesianServoMixin, BaseRobotAdapter):
    """Servo the measured pad midpoint with the native DROID flange controller."""

    cameras = CAMERAS
    default_image_size = 640
    private_state_fields = ("finger_gap_m",)
    _check_ended_first = True

    def __init__(
        self, *, env: Any, max_episode_steps: int = 10000, **kwargs: Any
    ) -> None:
        self._config = ControlConfig()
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
        super().__init__(
            env=env,
            max_episode_steps=min(limit for limit in limits if limit is not None),
            **kwargs,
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

    def _accept_motion(self, motion: dict[str, Any]) -> None:
        self._motion = motion
        self._accept_status(motion["status"])

    def _accept_status(self, status: dict[str, Any]) -> None:
        self._status = status
        self.env_steps = int(status["step"])
        self._success |= bool(status["success"])
        if status.get("env_end_reason") == "physics_diverged":
            self._progress_score = 0.0
            return
        raw_score = status.get("score")
        if raw_score is not None:
            try:
                val = float(raw_score)
                if np.isfinite(val):
                    self._progress_score = float(np.clip(val, 0.0, 1.0))
            except (TypeError, ValueError):
                pass

    def native_success(self) -> bool:
        return self._success

    def progress(self) -> float | None:
        if self._success:
            return 1.0
        if (
            self.infrastructure_error is not None
            or self._status.get("env_end_reason") == "physics_diverged"
            or (self._status["terminated"] and not self._status["truncated"])
        ):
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

    def _measure_native(self) -> Measurement:
        return Measurement(
            np.asarray(self._motion["flange_world_xyz"], dtype=np.float64),
            quat_to_rotmat(self._motion["flange_quaternion_wxyz"]),
            self._motion["opening"],
        )

    def _tcp_world(self) -> np.ndarray:
        return np.asarray(self._motion["tcp_world_xyz"], dtype=np.float64)

    def _servo_xyz(self, measured: Measurement) -> np.ndarray:
        del measured
        return self._tcp_world()

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        """Combine the simulator verdict and the toolkit step budget."""
        terminated = self.native_success() or (
            self._status["terminated"] and not self._status["truncated"]
        )
        truncated = not terminated and (
            self._status["truncated"]
            or bool(state.get("truncated"))
            or self.env_steps >= self._max_episode_steps
        )
        return {"terminated": terminated, "truncated": truncated}

    def jaw_mm(self) -> float:
        pads = np.asarray(self._motion["pad_centres_world_m"], dtype=np.float64)
        return round(float(np.linalg.norm(pads[0] - pads[1])) * 1000.0, 1)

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
            self._record_infrastructure_error(error, execution_uncertain=True)
            raise

    def _pose_action(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> np.ndarray:
        # Rotate about the pad midpoint, recomputing the flange offset at each step.
        tcp = self._tcp_world()
        rotvec = rotmat_to_rotvec(rotation @ current.rotation.T)
        axes = (
            rotvec_to_rotmat(_clip_norm(rotvec, self._config.rotation_step_rad))
            @ current.rotation
        )
        pad_offset = current.rotation.T @ (tcp - current.xyz)
        flange_target = xyz - axes @ pad_offset
        target_xyz = current.xyz + _clip_norm(
            flange_target - current.xyz, self._config.position_step_m
        )
        return np.r_[target_xyz, rotmat_to_wxyz(axes)]

    def set_gripper(self, opening: float) -> ToolResult:
        """Hold the TCP pose and drive the binary gripper."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        config = self._config
        opening_target = float(opening >= 0.5)
        start = self._measure_native()
        already_at_limit = (
            self._opening_target == opening_target
            and abs(start.opening - opening_target) <= config.opening_tolerance
        )
        self._check_cancelled()
        self._opening_target = opening_target
        target = self._tcp_world().copy()
        previous = start.opening
        prev_tcp = target
        start_step = self.env_steps
        still = 0
        tcp_still = 0
        if already_at_limit:
            reason: str | None = (
                None
                if abs(start.opening - opening) <= config.opening_tolerance
                else "binary_gripper"
            )
        else:
            reason = "max_steps"
        for _ in range(0 if already_at_limit else config.max_gripper_steps):
            if self.ended:
                reason = self.ended_reason()
                break
            current = self._measure_native()
            action = self._pose_action(current, target, start.rotation)
            self._step(action)
            if self.ended:
                reason = self.ended_reason()
                break
            measured = self.measure()
            tcp = self._tcp_world()
            still = (
                still + 1
                if abs(measured.opening - previous) < config.settle_opening
                else 0
            )
            tcp_still = (
                tcp_still + 1
                if float(np.linalg.norm(tcp - prev_tcp)) < config.settle_speed_m
                else 0
            )
            previous = measured.opening
            prev_tcp = tcp
            if still >= config.settle_steps:
                at_opening = (
                    abs(measured.opening - self._opening_target)
                    <= config.opening_tolerance
                )
                if self._opening_target == 0 and not at_opening:
                    reason = "blocked"
                    break
                tcp_distance = float(np.linalg.norm(tcp - target))
                if at_opening and (
                    tcp_distance <= config.position_tolerance_m
                    or tcp_still >= config.settle_steps
                ):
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
            status = observation["status"]
            if status["step"] != self.env_steps:
                raise RuntimeError("RoboLab advanced outside the acknowledged action")
            # A render can be the first read to detect physics divergence.
            if status != self._status:
                self._accept_status(status)
            return {
                camera: self._camera_capture(observation["vision"][camera])
                for camera in cameras
            }
        except ToolCancelled:
            raise
        except Exception as error:
            self._record_infrastructure_error(error, execution_uncertain=False)
            raise

    def _camera_capture(
        self, frame: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        depth = np.asarray(frame["distance_to_image_plane"], dtype=np.float32)
        depth = np.where(valid_depth(depth), depth, np.float32(np.nan))
        calibration = {
            "intrinsic_matrix": np.asarray(frame["intrinsic_matrix"]).tolist(),
            "camera_to_world": np.asarray(frame["camera_to_world"]).tolist(),
            "camera_axes": "USD +X right, +Y up, -Z forward",
            "raw_point_map_frame": "sim_world",
            "raw_point_map_unit": "m",
            "env_steps": self.env_steps,
        }
        return (
            np.asarray(frame["color"]).copy(),
            depth,
            calibration,
        )


def _shoulder_camera(task: dict[str, Any]) -> str:
    camera = task.get("shoulder_camera")
    left, right = CAMERAS[0], "over_shoulder_right_camera"
    if camera in (left, right):
        return camera
    if camera not in (None, "random"):
        raise ValueError(f"Unknown RoboLab shoulder_camera: {camera!r}")
    randomized = os.getenv("RPENT_ROBOLAB_RANDOMIZE_SHOULDER", "").strip().lower()
    flag = task.get("randomize_shoulder_camera")
    if flag is not None and not isinstance(flag, bool):
        raise ValueError("randomize_shoulder_camera must be a boolean")
    if camera == "random" or (
        flag if flag is not None else randomized in {"1", "true", "yes"}
    ):
        key = f"{task['task_name']}:{task['seed']}".encode()
        return (left, right)[hashlib.sha256(key).digest()[0] & 1]
    return left


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    cache: SceneCache | None = None,
    max_episode_steps: int = 10000,
    render_quality: str | None = None,
    **options: Any,
) -> Iterator[RolloutToolkit]:
    """Use the native absolute-IK controller and seed the benchmark verifier."""
    check_step_limit(max_episode_steps)
    name, seed = task["task_name"], task["seed"]
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Expected a RoboLab task class and a nonnegative integer seed")

    shoulder = _shoulder_camera(task)
    render_quality = resolve_render_quality(render_quality)

    def create():
        try:
            return RoboLabEpisodeRuntime(render_quality=render_quality)
        except BaseException:
            if cache is not None:
                cache.healthy = False
            raise

    # A rejected task has not opened a new scene. Keep the previous one.
    opened = False
    ready = False

    def discard(runtime):
        if opened:
            runtime.release_scene()

    # Kit can only be launched once per process. Close it on service exit.
    with (
        cache.use(render_quality, create, discard=discard)
        if cache is not None
        else closing(create()) as runtime
    ):
        try:
            scene = runtime.open_episode(
                task=name,
                seed=seed,
                max_episode_steps=max_episode_steps,
                active_shoulder=shoulder,
            )
            opened = True
            with bind_episode(
                RoboLabPrimitives,
                scene,
                Path(__file__).parent / "prompts" / "rollout.md",
                init_state_id=seed,
                max_episode_steps=max_episode_steps,
                cache=cache,
                **options,
            ) as toolkit:
                ready = True
                yield toolkit
        except BaseException as exc:
            if cache is not None and not ready and not isinstance(exc, ValueError):
                cache.healthy = False
            raise
        finally:
            if runtime.failed and cache is not None:
                cache.healthy = False
                cache.discard()
