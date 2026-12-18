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

"""RPC client for one RoboLab episode."""

from __future__ import annotations

from typing import Any

import numpy as np

from robots.robolab.lento.sensors import CAMERAS, HEIGHT, SNAPSHOT_VERSION, WIDTH
from rpent.components.env.client import BaseEnvClient


class RoboLabEnvClient(BaseEnvClient):
    """Use the shared environment RPC routes and expose native episode status."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.reset": 300.0,
        "env.step": 120.0,
        "env.chunk_step": 600.0,
    }

    def __init__(self, client: Any, *, expected_meta: dict[str, Any]) -> None:
        self.terminated = False
        self.truncated = False
        self.last_info: dict[str, Any] = {}
        super().__init__(client, expected_meta=expected_meta)

    def reset(self) -> dict[str, Any]:
        self.terminated = False
        self.truncated = False
        self.last_info = {}
        self._snapshot_identity = None
        self._motion_unknown = True
        obs = super().reset()
        self._motion_unknown = False
        return obs

    def step(self, flat_action: Any) -> tuple:
        self._check_motion_known()
        if self.terminated or self.truncated:
            raise RuntimeError("RoboLab episode has ended")
        result = super().step(flat_action)
        self.terminated = bool(result[2])
        self.truncated = bool(result[3])
        self.last_info = dict(result[4])
        return result

    def chunk_step(
        self, flat_actions: Any, *, return_all_frames: bool = False
    ) -> tuple:
        self._check_motion_known()
        if self.terminated or self.truncated:
            raise RuntimeError("RoboLab episode has ended")
        result = super().chunk_step(flat_actions, return_all_frames=return_all_frames)
        self.terminated = bool(result[2])
        self.truncated = bool(result[3])
        self.last_info = dict(result[4])
        return result

    def get_status(self) -> dict[str, Any]:
        return self._client.call("env.get_status", timeout_s=self._TIMEOUT_S["default"])

    def task_status(self) -> dict:
        """Read native success without inferring it from termination."""
        raw = self._client.call("env.task_status", timeout_s=self._TIMEOUT_S["default"])
        if raw["success"] is not None and type(raw["success"]) is not bool:
            raise ValueError("Expected a boolean or undetermined native success")
        return {
            "episode_id": raw["episode_id"],
            "control_steps": raw["control_steps"],
            "task_success": raw["success"],
            "terminated": raw["terminated"],
            "truncated": raw["truncated"],
        }

    def _check_motion_known(self):
        if self._motion_unknown:
            raise RuntimeError("RoboLab execution state unknown; reset required")

    def motion_state(self) -> dict:
        """Read current targets, limits and measured pose."""
        raw = self._client.call(
            "env.motion_state", timeout_s=self._TIMEOUT_S["default"]
        )
        _validate_motion(raw)
        return raw

    def solve_ik(
        self, xyz: list, quaternion_xyzw: list, *, expected_state_id: str
    ) -> dict:
        """Request a seven-joint target for the specified state."""
        self._check_motion_known()
        reply = self._client.call(
            "env.solve_ik",
            kwargs={
                "xyz": xyz,
                "quaternion_xyzw": quaternion_xyzw,
                "expected_state_id": expected_state_id,
            },
            timeout_s=self._TIMEOUT_S["default"],
        )
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            raise RuntimeError("malformed native IK reply")
        if reply["ok"]:
            _array(reply["joint_positions_rad"], (7,))
            if reply.get("state_id") != expected_state_id:
                raise RuntimeError("native IK reply belongs to another state")
        elif not isinstance(reply.get("reason"), str) or not reply["reason"]:
            raise RuntimeError("native IK rejection has no reason")
        return reply

    def apply_joint_target(self, action: list, *, state: dict) -> dict:
        """Block further execution until reset if acknowledgment is lost."""
        self._check_motion_known()
        values = _array(action, (8,))
        limits = np.asarray(state["arm_limits_rad"])
        if (
            np.any(values[:7] < limits[:, 0])
            or np.any(values[:7] > limits[:, 1])
            or values[-1] not in (0, 1)
        ):
            raise ValueError(
                "joint command outside native limits or nonbinary gripper target"
            )
        try:
            reply = self._client.call(
                "env.apply_joint_target",
                args=(action,),
                kwargs={"expected_state_id": state["state_id"]},
                timeout_s=self._TIMEOUT_S["env.step"],
            )
            if not isinstance(reply, dict) or type(reply.get("accepted")) is not bool:
                raise ValueError("malformed native execution reply")
            after = reply["state"]
            _validate_motion(after)
            count = reply["executed_steps"]
            if type(count) is not int or count != int(reply["accepted"]):
                raise ValueError("invalid native executed step count")
            if reply["accepted"]:
                if (
                    after["episode_id"] != state["episode_id"]
                    or after["control_steps"] != state["control_steps"] + 1
                ):
                    raise ValueError("native execution source mismatch")
            self.terminated = after["task_status"]["terminated"]
            self.truncated = after["task_status"]["truncated"]
            self.last_info = dict(after["task_status"])
            return reply
        except Exception as exc:
            self._motion_unknown = True
            raise RuntimeError(
                "RoboLab execution state unknown; reset required"
            ) from exc

    def sensor_snapshot(self) -> dict:
        """Reject replayed captures and incompatible camera streams."""
        raw = self._client.call(
            "env.sensor_snapshot", timeout_s=self._TIMEOUT_S["env.step"]
        )
        if (
            raw["schema_version"] != SNAPSHOT_VERSION
            or not raw["episode_id"]
            or not raw["observation_id"]
        ):
            raise ValueError("Invalid RoboLab snapshot identity")
        if (
            type(raw["capture_index"]) is not int
            or raw["capture_index"] < 1
            or not np.isfinite(raw["simulation_time_s"])
        ):
            raise ValueError("Invalid RoboLab capture counter or clock")
        if (
            raw["robot"]["control_steps"] != raw["control_steps"]
            or raw["control_steps"] < 0
        ):
            raise ValueError("Inconsistent snapshot step count")
        if [f["camera"] for f in raw["cameras"]] != list(CAMERAS):
            raise ValueError("Expected RoboLab shoulder and wrist cameras")
        for frame in raw["cameras"]:
            rgb = _array(frame["rgb_top_down"], (HEIGHT, WIDTH, 3))
            depth = _array(frame["depth_meters"], (HEIGHT, WIDTH))
            cal = frame["calibration"]
            if (
                rgb.dtype != np.uint8
                or (depth < 0).any()
                or (cal["width"], cal["height"]) != (WIDTH, HEIGHT)
            ):
                raise ValueError("Expected native 512x288 RGB-D and calibration")
            k = _array(cal["intrinsic_K"], (3, 3))
            _array(cal["extrinsic_cam2world"], (4, 4))
            if min(k[0, 0], k[1, 1]) <= 0:
                raise ValueError("Expected positive camera focal lengths")
        previous = self._snapshot_identity
        if previous is not None:
            episode, observation, steps, capture, clock = previous
            if raw["episode_id"] != episode:
                raise ValueError("RoboLab episode changed without client reset")
            if (
                raw["observation_id"] == observation
                or raw["control_steps"] < steps
                or raw["capture_index"] <= capture
                or raw["simulation_time_s"] < clock
            ):
                raise ValueError("stale RoboLab snapshot")
        self._snapshot_identity = (
            raw["episode_id"],
            raw["observation_id"],
            raw["control_steps"],
            raw["capture_index"],
            raw["simulation_time_s"],
        )
        return raw


def _array(value, shape):
    array = np.asarray(value)
    if (
        array.shape != shape
        or not np.issubdtype(array.dtype, np.number)
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"invalid RoboLab measurement, expected finite {shape}")
    return array


def _validate_motion(raw):
    if not isinstance(raw, dict) or not all(
        isinstance(raw.get(k), str) and raw[k] for k in ("episode_id", "state_id")
    ):
        raise ValueError("invalid RoboLab motion identity")
    if type(raw.get("control_steps")) is not int or raw["control_steps"] < 0:
        raise ValueError("invalid RoboLab motion counter")
    robot = raw["robot"]
    _array(robot["arm_joint_positions_rad"], (7,))
    _array(robot["eef_position_world_m"], (3,))
    quaternion = _array(robot["eef_quaternion_xyzw"], (4,))
    if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-5):
        raise ValueError("invalid measured TCP orientation")
    _array(robot["gripper_joint_positions_rad"], (1,))
    limits = _array(raw["arm_limits_rad"], (7, 2))
    if (limits[:, 0] >= limits[:, 1]).any():
        raise ValueError("invalid native joint limits")
    if raw.get("gripper_target_native") is not None and (
        type(raw["gripper_target_native"]) is not int
        or raw["gripper_target_native"] not in (0, 1)
    ):
        raise ValueError("invalid native gripper target")
    status = raw["task_status"]
    if any(type(status.get(k)) is not bool for k in ("terminated", "truncated")):
        raise ValueError("invalid native termination")
