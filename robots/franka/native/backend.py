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

"""Native Franky motion and Robotiq feedback behind the RPent environment contract."""

import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from robots.franka.flash.common import vector
from robots.franka.native.cartesian import (
    DEFAULT_DURATION_S,
    ObserverStop,
    require_stationary,
)
from robots.franka.native.tool_frames import ee_to_grasp_tcp
from robots.franka.runtime_config import CONTROL


def pose7(matrix):
    return [
        *matrix[:3, 3].tolist(),
        *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    ]


class NativeBackend:
    def __init__(self, arm, gripper, cameras, config, workspace):
        self.arm = arm
        self.gripper = gripper
        self.cameras = cameras
        self.config = config
        self.workspace = workspace
        self._gripper_lock = threading.Lock()
        self._closed = threading.Event()
        self._motion_fault = None
        self._abort = threading.Event()
        self._motions = threading.Lock()
        self.arm.observer_stop_requested = lambda: (
            self._closed.is_set() or self._abort.is_set()
        )

    def _transform(self, raw):
        return ee_to_grasp_tcp(
            raw.F_T_EE.matrix,
            self.config["grasp_tcp_flange_xyz_m"],
            self.config.get("pen_offset_tcp_m"),
        )

    def get_env_meta(self):
        return {
            "backend": "native_fr3",
            "action_dim": 7,
            "global_grasp_offset_base_m": self.config.get(
                "global_grasp_offset_base_m", [0, 0, 0]
            ),
        }

    def reset(self):
        """Attach to the current state without homing or activating hardware."""
        return {"ok": True, "robot_state": self.get_robot_state()}

    def get_robot_state(self):
        raw = self.arm._robot.state
        ee = np.asarray(raw.O_T_EE.matrix)
        with self._gripper_lock:
            status = self.gripper.checked_status()
        return {
            "raw_base_state": {
                "tcp_pose": pose7(ee @ self._transform(raw)),
                "ee_pose": pose7(ee),
                "motion_reference": "pen_tip"
                if self.config.get("pen_offset_tcp_m") is not None
                else "pad_center_tcp",
                **(
                    {"board_z_m": self.config["board_z_m"]}
                    if "board_z_m" in self.config
                    else {}
                ),
                "joint_positions": list(raw.q),
                "joint_velocities": list(raw.dq),
                "gripper": status,
                "gripper_open": status["position"] <= 3,
            }
        }

    def get_observation(self):
        return self.cameras.capture()

    def get_camera_meta(self):
        return self.cameras.meta

    def abort_motion(self):
        self._abort.set()

    def shutdown(self):
        self._closed.set()
        with self._motions:
            pass  # Drain the owner before disconnecting its devices.

    def _check_available(self):
        if self._closed.is_set():
            raise RuntimeError("Native environment is shutting down")
        if self._motion_fault is not None:
            raise RuntimeError(
                "Prior native motion failed; inspect the controller before reconnecting"
            ) from self._motion_fault

    def _wait_gripper(self, target):
        deadline = time.monotonic() + 5
        while True:
            raw = self.arm._robot.state
            self.arm.check_motion_state(raw)
            require_stationary(raw, self.arm._franky.RobotMode.Idle)
            status = self.gripper.checked_status()
            if (
                status["gGTO"] == 1
                and status["position_echo"] == target
                and status["gOBJ"] in (1, 2, 3)
            ):
                return status
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Robotiq did not settle at target {target}: {status}"
                )
            time.sleep(0.05)

    def set_gripper(self, *, open):
        with self._motions, self._gripper_lock:
            self._check_available()
            self._abort.clear()
            raw = self.arm._robot.state
            self.arm.check_motion_state(raw)
            require_stationary(raw, self.arm._franky.RobotMode.Idle)
            target = 0 if open else 255
            self.gripper._goto(
                target,
                self.config["gripper_speed_register"] / 255,
                self.config["gripper_force_register"] / 255,
            )
            try:
                status = self._wait_gripper(target)
            except ObserverStop:
                return {"ok": False, "aborted": True, "status": "aborted"}
            return {
                "ok": status["gOBJ"] == (3 if open else 2),
                "gripper": status,
                "target_gripper_open": open,
            }

    def move_delta(self, delta_xyz):
        return self._move(delta_xyz, [0, 0, 0])

    def rotate_delta(self, delta_rpy):
        return self._move([0, 0, 0], delta_rpy)

    def _move(self, delta_xyz, delta_rpy):
        with self._motions:
            self._check_available()
            self._abort.clear()
            with self._gripper_lock:
                status = self.gripper.checked_status()
                if status["gGTO"] == 1 and status["gOBJ"] == 0:
                    self._wait_gripper(status["position_echo"])
            raw = self.arm._robot.state
            ee_tcp = self._transform(raw)
            start = np.asarray(raw.O_T_EE.matrix) @ ee_tcp
            goal = start.copy()
            goal[:3, 3] += vector(delta_xyz)
            rotation = vector(delta_rpy)
            goal[:3, :3] = (
                Rotation.from_euler("xyz", rotation).as_matrix() @ start[:3, :3]
            )
            lower, upper = (
                self.workspace["ee_pose_limit_min"],
                self.workspace["ee_pose_limit_max"],
            )
            if np.any(goal[:3, 3] < lower[:3]) or np.any(goal[:3, 3] > upper[:3]):
                raise ValueError("TCP target outside configured workspace")
            if np.any(rotation):
                low_rpy = np.asarray(lower[3:], dtype=float)
                high_rpy = np.asarray(upper[3:], dtype=float)
                mid_rpy = 0.5 * (low_rpy + high_rpy)
                angles = Rotation.from_matrix(goal[:3, :3]).as_euler("xyz")
                angles = mid_rpy + (angles - mid_rpy + np.pi) % (2 * np.pi) - np.pi
                if np.any(angles < low_rpy) or np.any(angles > high_rpy):
                    raise ValueError("TCP rotation outside configured workspace")
            try:
                final = self.arm.move_ee_motion(
                    goal @ np.linalg.inv(ee_tcp), DEFAULT_DURATION_S
                )
            except ObserverStop:
                return {"ok": False, "aborted": True, "status": "aborted"}
            except Exception as exc:
                self._motion_fault = exc
                raise
            actual = np.asarray(final.O_T_EE.matrix) @ self._transform(final)
            error = np.linalg.norm(actual[:3, 3] - goal[:3, 3])
            angle_error = Rotation.from_matrix(
                goal[:3, :3] @ actual[:3, :3].T
            ).magnitude()
            result = {
                "ok": True,
                "command_completed": True,
                "target_reached": bool(
                    error <= CONTROL["move"]["tolerance_m"]
                    and angle_error <= CONTROL["rotate"]["tolerance_rad"]
                ),
                "final_error_rad": float(angle_error),
                "final_error_m": float(error),
                "start_tcp_pose": pose7(start),
                "final_tcp_pose": pose7(actual),
                "target_tcp_pose": pose7(goal),
            }
            board = self.config.get("board_z_m")
            if (
                board is not None
                and abs(actual[2, 3] - board) <= 0.005
                and goal[2, 3] < start[2, 3]
                and actual[2, 3] - goal[2, 3] >= 0.008
                and np.linalg.norm(actual[:3, 3] - start[:3, 3]) <= 0.002
            ):
                result["pen_motion_warning"] = {
                    "reason": "Downward target missed near board",
                    "actual_z_m": actual[2, 3],
                    "target_z_m": goal[2, 3],
                }
            return result

    def chunk_step(self, *args, **kwargs):
        raise ValueError("Native Franka backend supports analytic primitives only")
