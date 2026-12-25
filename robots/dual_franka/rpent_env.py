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

"""RPent observations on top of the official RLinf dual-Franka environment."""

from __future__ import annotations

import copy
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register
from rlinf.envs.real.franka.dual_franka_tcp import DualFrankaTCPEnv
from rlinf.envs.real.wrappers import build_stack
from rlinf.robotics import DualFrankaRobot
from rlinf.robotics.parts.cameras import Camera, CameraInfo, RealSenseCamera
from rlinf.robotics.parts.end_effectors import EndEffector

from robots.dual_franka.origin_video import CAMERA_VIDEOS, OriginRecorder
from robots.franka.native.waypoint_arm import WaypointFrankyArm
from robots.franka.native.waypoint_protocol import ControllerStopped
from robots.franka.rpent_env import realsense_color_intrinsics

_CAMERA_FRAME_TIMEOUT_S = 0.5
_REALSENSE_BACKEND = "rpent_realsense"
_CHECKED_GRIPPER = "rpent_robotiq_2f85"


@Camera.register(_REALSENSE_BACKEND)
class RPentRealSenseCamera(RealSenseCamera):
    """Expose projection metadata from the camera's existing SDK connection."""

    _origin_recorder: OriginRecorder | None = None

    def set_origin_recording(
        self, marker: str, enabled: bool, start_time: float
    ) -> dict[str, Any]:
        """Run the encoder alongside the capture loop in this camera's process."""
        try:
            current = self._origin_recorder
            if enabled:
                if current is not None and current.active:
                    raise RuntimeError("Camera is already recording another episode")
                recorder = OriginRecorder(
                    Path(marker),
                    self.camera_info.name,
                    self.camera_info.fps,
                    lambda: self._latest_frame,
                )
                recorder.start(start_time)
                self._origin_recorder = recorder
                return {"ok": True}
            if current is None or current.marker != Path(marker):
                return {"ok": False, "error": "No matching recording session"}
            self._origin_recorder = None
            return {"ok": True, **current.stop()}
        except Exception as exc:
            # A rejected recording must never terminate a camera actor.
            return {"ok": False, "error": str(exc)}

    def get_color_intrinsics(self) -> dict[str, Any]:
        """Read serializable intrinsics on the node that owns the camera."""
        return realsense_color_intrinsics(self)


class RPentFrankyArm(WaypointFrankyArm):
    """Keep SDK state and model queries on the worker owning the FCI session."""

    # Hardware-side libfranka collision-reflex thresholds for this rig:
    # J1-J7 torque thresholds in Nm, followed by Cartesian force/torque
    # thresholds in N/Nm.  Keep all axes at the requested 100 threshold.
    TORQUE_THRESHOLD = [100.0] * 7
    FORCE_THRESHOLD = [100.0] * 6

    _controller_fault: str | None = None

    def _check_tracking_motion(self) -> None:
        if self._controller_fault:
            raise ControllerStopped(self._controller_fault)
        try:
            super()._check_tracking_motion()
        except RuntimeError as exc:
            self._controller_fault = str(exc)
            # Holding the exception's traceback would keep the old SDK tracker alive.
            self._tracking_error = None
            raise ControllerStopped(self._controller_fault) from exc

    def get_state(self) -> Any:
        """Transport a stopped controller as data across RLinf's fatal wait boundary."""
        try:
            return super().get_state()
        except ControllerStopped as exc:
            return {"controller_fault": str(exc)}
        except (self._franky.NetworkException, RuntimeError) as exc:
            # Franky also exposes a lost state connection as a plain RuntimeError.
            if (
                not isinstance(exc, self._franky.NetworkException)
                and str(exc).strip() != "Net Exception"
            ):
                raise
            # An exception escaping this worker kills the parent RLinf environment.
            self._controller_fault = f"FCI state read failed: {exc}"
            return {"controller_fault": self._controller_fault}

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Report failed tracking without retrying a target that may have moved."""
        try:
            return super().send_action(action)
        except ControllerStopped as exc:
            return {"controller_fault": str(exc)}

    def reported_stop_is_idle(self) -> bool:
        """Read FCI only if this arm has previously reported a motion error."""
        if self._controller_fault is None:
            return True
        robot = self._robot
        if robot is None:
            return False
        try:
            state = robot.state
            return (
                not robot.is_in_control
                and int(state.robot_mode) == 1
                and not robot.has_errors
                and np.max(np.abs(state.dq)) < 0.015
            )
        except Exception:
            return False

    def refresh_stopped(self) -> bool:
        """Forget a past motion error when the existing arm session is usable."""
        if self._controller_fault is None:
            return True
        # RLinf requires a reconnect for a failed impedance tracker.
        if self._tracker is not None or self._cart_tracker is not None:
            return False
        if not self.reported_stop_is_idle():
            return False
        # A failed stop/join can leave the tracker exception after releasing it.
        self._tracking_error = None
        self._controller_fault = None
        return True

    def reconnect_stopped(self) -> dict[str, Any]:
        """Reopen only a stopped, stationary arm on its owning worker."""
        if not self._controller_fault:
            return {"ok": True, "reconnected": False}
        try:
            if self._robot is not None:
                state = self._robot.state
                if (
                    self._robot.is_in_control
                    or int(state.robot_mode) not in (1, 4)
                    or not np.max(np.abs(state.dq)) < 0.015
                ):
                    raise RuntimeError(
                        f"未确认机械臂已停稳或模式不允许重连：{state.robot_mode}"
                    )
                self.disconnect()
                self._tracking_error = None
            try:
                self.connect()
            except Exception:
                # RLinf acquires the claim before opening the SDK connection.
                # A failed _open() has no _device for disconnect() to release.
                if self._device is None:
                    self._robot = None
                    self._claim.release()
                raise
            if self._robot.has_errors or int(self._robot.state.robot_mode) != 1:
                raise RuntimeError("重连后机械臂未处于无故障的 Idle 状态")
            self._controller_fault = None
            return {"ok": True, "reconnected": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


class _RPentDualRobot(DualFrankaRobot):
    @classmethod
    def end_effector_class(cls, **settings: Any) -> type[EndEffector]:
        """Use the non-moving Robotiq connection for the designated rig."""
        if (
            not settings.get("end_effector_type")
            and settings.get("gripper_type") == _CHECKED_GRIPPER
        ):
            from robots.dual_franka.robotiq import Robotiq2F85

            return Robotiq2F85
        return super().end_effector_class(**settings)

    @classmethod
    def declare_arm(
        cls, robot_ip: str | None, *, node_rank: int, name: str, **settings: Any
    ) -> RPentFrankyArm:
        """Use the RPC-aware driver for both arms, retaining RLinf placement."""
        return RPentFrankyArm.declare(
            cls.resolved_ip(robot_ip, node_rank=node_rank, name=name),
            node_rank=node_rank,
            worker_name=name,
            **settings,
        )


class RPentDualFrankaEnv(DualFrankaTCPEnv):
    """Preserve policy observations and retain their uncropped RGB-D for RPent."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._rpent_camera_snapshot: dict[str, dict[str, np.ndarray]] | None = None
        super().__init__(*args, **kwargs)

    def _setup_hardware(self) -> None:
        # DualFrankaBaseEnv hardcodes its robot class. Keep its placement,
        # camera declarations and end effectors with the extended arm driver.
        if self.env_idx < 0:
            raise ValueError("Expected a nonnegative dual-Franka environment index")
        left_node, right_node = self._resolve_controller_node_ranks()
        arm_cameras, base_cameras = self._camera_declarations()
        hw = self.hardware
        self.robot = _RPentDualRobot.build(
            left_robot_ip=hw.left_robot_ip,
            right_robot_ip=hw.right_robot_ip,
            env_idx=self.env_idx,
            left_node_rank=left_node,
            right_node_rank=right_node,
            worker_rank=self.env_worker_rank,
            left_gripper_type=hw.left_gripper_type,
            right_gripper_type=hw.right_gripper_type,
            left_gripper_connection=hw.left_gripper_connection,
            right_gripper_connection=hw.right_gripper_connection,
            left_compliance=self._side_compliance("left"),
            right_compliance=self._side_compliance("right"),
            realtime_config=hw.realtime_config,
            arm_cameras=arm_cameras,
            cameras=base_cameras,
        )
        self.robot.connect()
        left, right = self.robot.child("left"), self.robot.child("right")
        self._left_arm = left.child("arm", RPentFrankyArm)
        self._right_arm = right.child("arm", RPentFrankyArm)
        self._left_hand = left.child("end_effector", EndEffector)
        self._right_hand = right.child("end_effector", EndEffector)
        self.checked_hands = {
            arm: hand
            for arm, hand in (("left", self._left_hand), ("right", self._right_hand))
            if getattr(hw, f"{arm}_gripper_type") == _CHECKED_GRIPPER
        }

    def _run_arm_calls(self, left, right):
        results = super()._run_arm_calls(left, right)
        for side, result in zip(("left", "right"), results, strict=True):
            if isinstance(result, dict) and "controller_fault" in result:
                raise ControllerStopped(f"{side}: {result['controller_fault']}")
        return results

    def refresh_stopped_arms(self) -> bool:
        """Reconcile the two arm owners' recorded stops with their FCI sessions."""
        return all(arm.refresh_stopped() for arm in (self._left_arm, self._right_arm))

    def reported_stops_are_idle(self) -> bool:
        """Read reported stops without changing either arm's tracking session."""
        return all(
            arm.reported_stop_is_idle() for arm in (self._left_arm, self._right_arm)
        )

    def reconnect_stopped_arms(self) -> list[str]:
        """Restore failed sessions without touching cameras, grippers or healthy arms."""
        reconnected = []
        for index, ctrl in enumerate((self._left_arm, self._right_arm)):
            side = ("left", "right")[index]
            result = ctrl.reconnect_stopped()
            if not result["ok"]:
                raise RuntimeError(f"{side}: {result['error']}")
            if result["reconnected"]:
                self._prev_step_quat[index] = None
                reconnected.append(side)
        self.get_tcp_pose()
        return reconnected

    def set_origin_recording(self, marker: str, enabled: bool) -> dict[str, Any]:
        """Start or finalize the three RGB streams on the same time base."""
        if not isinstance(enabled, bool) or not isinstance(marker, str):
            raise ValueError("Expected a recording marker and boolean enabled")
        cameras = {key: self._cameras[key] for key in CAMERA_VIDEOS}
        start_time = time.monotonic()

        def update(key: str) -> tuple[str, dict[str, Any]]:
            try:
                result = cameras[key].set_origin_recording(marker, enabled, start_time)
            except Exception as exc:
                result = {"ok": False, "error": str(exc)}
            return CAMERA_VIDEOS[key], result

        with ThreadPoolExecutor(max_workers=len(cameras)) as pool:
            results = dict(pool.map(update, cameras))
        errors = [
            f"{name}: {result['error']}"
            for name, result in results.items()
            if not result["ok"]
        ]
        if errors:
            if enabled:
                for key, camera in cameras.items():
                    if results[CAMERA_VIDEOS[key]]["ok"]:
                        camera.set_origin_recording(marker, False, start_time)
            return {"ok": False, "error": " | ".join(errors), "videos": results}
        return {"ok": True, "videos": results}

    def waypoint_arms(self) -> list[str]:
        """Query each SDK on its owner, including on multi-node rigs."""
        if self.config.is_dummy:
            return []
        return [
            name
            for name, arm in (("left", self._left_arm), ("right", self._right_arm))
            if name in self.checked_hands and arm.supports_waypoints()
        ]

    def get_native_state(
        self, arm: str, pad: list[float], feedback: dict[str, Any]
    ) -> dict[str, Any]:
        """Read the selected native controller through the same bound session."""
        ctrl = self._left_arm if arm == "left" else self._right_arm
        return ctrl.get_native_state(pad, feedback)

    def move_native_pose(
        self, arm: str, request: dict[str, Any], feedback: dict[str, Any]
    ) -> dict[str, Any]:
        """Route one absolute target without stepping the other arm or either jaw."""
        ctrl = self._left_arm if arm == "left" else self._right_arm
        try:
            result = ctrl.move_native_pose(request, feedback)
        finally:
            self._prev_step_quat[0 if arm == "left" else 1] = None
        if "controller_fault" in result:
            raise ControllerStopped(f"{arm}: {result['controller_fault']}")
        return result

    def initialize_at_current_pose(self, vector_env: Any) -> None:
        """Initialize Gym and RLinf bookkeeping without homing or clearing faults."""
        self._starting_rpc = True
        try:
            vector_env.reset()
        finally:
            self._starting_rpc = False

    def reset(self, *, seed=None, options=None):
        if not getattr(self, "_starting_rpc", False):
            return super().reset(seed=seed, options=options)
        # The newly constructed env already has fresh counters. RLinf's normal
        # reset clears hardware faults even with skip_reset_to_home=True.
        gym.Env.reset(self, seed=seed)
        if not self.config.is_dummy:
            self.get_tcp_pose()
        return self._get_observation(), {}

    def _camera_infos(self) -> list[CameraInfo]:
        # A public method on this driver is also forwarded by RLinf's remote
        # camera handle; SDK profile objects themselves cannot cross that boundary.
        return [
            replace(info, camera_type=_REALSENSE_BACKEND)
            if info.camera_type == "realsense"
            else info
            for info in super()._camera_infos()
        ]

    def _get_camera_observation(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Collect once for policy and perception, invalidating stale raw data."""
        self._rpent_camera_snapshot = None
        frames: dict[str, np.ndarray] = {}
        depths: dict[str, np.ndarray] = {}
        raw_frames: dict[str, np.ndarray] = {}
        raw_depths: dict[str, np.ndarray] = {}
        display_frames: dict[str, np.ndarray] = {}
        all_fresh = True

        for name, camera in self._cameras.items():
            try:
                # A RealSense may take seconds to produce its first aligned
                # frame. Retry inside the owning worker: a queue.Empty crossing
                # the RLinf RPC boundary can terminate the whole env group.
                if name not in self._last_camera_frame:
                    reading = camera.get_observation(
                        timeout=5.0,
                        attempts=3,
                        wait=0.5,
                        max_age=_CAMERA_FRAME_TIMEOUT_S,
                    )
                else:
                    reading = camera.get_observation(
                        timeout=_CAMERA_FRAME_TIMEOUT_S,
                        max_age=_CAMERA_FRAME_TIMEOUT_S,
                    )
            except queue.Empty:
                # Preserve RLinf's policy fallback during camera recovery, but
                # never present its old image as a fresh projection observation.
                cached = self._last_camera_frame.get(name)
                if cached is None:
                    raise RuntimeError(
                        f"Camera {name} stalled with no cached frame to fall back to."
                    ) from None
                self._logger.error("Camera %s stalled; using the last frame.", name)
                reading = cached
                all_fresh = False

            raw_frames[name] = reading["frame"][..., ::-1].copy()
            reshape_size = self.observation_space["frames"][name].shape[:2][::-1]
            cropped, resized = self._crop_frame(reading["frame"], reshape_size)
            frames[name] = resized[..., ::-1]
            display_frames[name] = resized
            display_frames[f"{name}_full"] = cropped
            if "depth" in reading:
                raw_depths[name] = reading["depth"].copy()
                _, depths[name] = self._crop_frame(
                    reading["depth"], reshape_size, interpolation=cv2.INTER_NEAREST
                )
            self._last_camera_frame[name] = reading

        self.camera_player.put_frame(display_frames)
        if all_fresh:
            self._rpent_camera_snapshot = {
                "raw_frames": raw_frames,
                "raw_depths": raw_depths,
            }
        return frames, depths

    def get_raw_camera_metadata(self) -> dict[str, dict[str, Any]]:
        """Describe the complete, uncropped snapshot and supported calibration."""
        if self.config.is_dummy:
            return {}
        snapshot = self._rpent_camera_snapshot
        if snapshot is None:
            raise RuntimeError(
                "No fresh complete camera snapshot; acquire an observation first."
            )
        metadata = {}
        for name, camera in self._cameras.items():
            info = camera.camera_info
            depth = snapshot["raw_depths"].get(name)
            intrinsics = (
                camera.get_color_intrinsics()
                if isinstance(camera, RPentRealSenseCamera)
                else None
            )
            frame = snapshot["raw_frames"][name]
            height, width = frame.shape[:2]
            metadata[name] = {
                "name": name,
                "serial_number": info.serial_number,
                "camera_type": "realsense"
                if info.camera_type == _REALSENSE_BACKEND
                else info.camera_type,
                "raw_resolution": [width, height],
                "output_resolution": [width, height],
                "crop_bounds_xyxy": [0, 0, width, height],
                "crop_region": None,
                "depth_scale": float(camera.depth_scale),
                "depth_unit": "m" if depth is not None else None,
                "depth_aligned_to_color": bool(info.enable_depth),
                "extrinsic_cam2base": None,
                "extrinsic_cam2ee": None,
                "raw_color_intrinsics": intrinsics,
                "intrinsic_K": (
                    [
                        [intrinsics["fx"], 0.0, intrinsics["ppx"]],
                        [0.0, intrinsics["fy"], intrinsics["ppy"]],
                        [0.0, 0.0, 1.0],
                    ]
                    if intrinsics is not None
                    else None
                ),
                "depth_enabled": bool(info.enable_depth),
                "depth_available": depth is not None,
                "projection_supported": depth is not None and intrinsics is not None,
                "rgb_shape": list(frame.shape),
                "depth_shape": None if depth is None else list(depth.shape),
            }
        return metadata

    def get_raw_camera_snapshot(self) -> dict[str, Any]:
        """Copy the preceding acquisition, or return empty physical views in dummy mode."""
        if self.config.is_dummy:
            return {"raw_frames": {}, "raw_depths": {}, "camera_meta": {}}
        metadata = self.get_raw_camera_metadata()
        return {
            **copy.deepcopy(self._rpent_camera_snapshot),
            "camera_meta": metadata,
        }


def create_rpent_dual_franka_env(
    override_cfg: dict,
    worker_info: object,
    robot_info: object,
    env_idx: int,
    env_cfg: dict,
) -> gym.Env:
    """Create the dual-Franka adapter with RLinf's standard wrapper stack."""
    env = RPentDualFrankaEnv(
        override_cfg=override_cfg,
        worker_info=worker_info,
        robot_info=robot_info,
        env_idx=env_idx,
    )
    try:
        return build_stack(env, env_cfg)
    except BaseException:
        env.close()
        raise


def register_rpent_dual_franka_env() -> None:
    """Register the RPent dual-Franka adapter with Gymnasium."""
    if "RPentDualFrankaTCPEnv-v1" not in gym.registry:
        register(
            id="RPentDualFrankaTCPEnv-v1",
            entry_point="robots.dual_franka.rpent_env:create_rpent_dual_franka_env",
        )
